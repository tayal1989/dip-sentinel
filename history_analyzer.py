"""Historical market/NAV data fetching and 5-year drawdown analysis engine."""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from datetime import date
from typing import Any

import numpy as np
import pandas as pd
import requests
import yfinance as yf

logger = logging.getLogger(__name__)

MFAPI_BASE_URL = "https://api.mfapi.in/mf"


@dataclass(slots=True)
class HistoricalMetrics:
    """Computed 5-year drawdown, forward return, and technical indicators."""

    asset_id: str
    as_of_date: str
    current_price: float
    high_52w: float
    drawdown_pct: float
    reference_threshold_pct: float
    history_start_date: str
    data_points: int
    dip_episode_count_5y: int
    days_at_or_below_pct_5y: float
    forward_sample_basis: str
    fwd_6m_avg_pct: float | None
    fwd_6m_median_pct: float | None
    fwd_6m_win_rate_pct: float | None
    fwd_6m_count: int
    fwd_1y_avg_pct: float | None
    fwd_1y_median_pct: float | None
    fwd_1y_win_rate_pct: float | None
    fwd_1y_count: int
    dma_200: float | None
    dist_from_200dma_pct: float | None
    rsi_14: float | None

    def to_dict(self) -> dict[str, Any]:
        """Serialize metrics cleanly for JSON and LLM prompts."""
        return asdict(self)


def _normalize_series(series: pd.Series) -> pd.Series:
    """Sort, deduplicate, drop NaNs/non-positive values, and strip timezone."""
    cleaned = pd.to_numeric(series, errors="coerce").dropna()
    cleaned = cleaned[cleaned > 0]
    idx = pd.to_datetime(cleaned.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    cleaned.index = idx.normalize()
    cleaned = cleaned[~cleaned.index.duplicated(keep="last")].sort_index()
    return cleaned.astype(float)


def fetch_yfinance_history(
    ticker: str,
    years: int = 5,
    timeout: int = 20,
) -> pd.Series:
    """Fetch daily close prices from yfinance (with 1-year warmup for rolling 52W high)."""
    warmup_years = years + 1
    logger.info("Fetching %dy history for yfinance ticker %s", warmup_years, ticker)
    instrument = yf.Ticker(ticker)
    df = instrument.history(period=f"{warmup_years}y", interval="1d", auto_adjust=False, timeout=timeout)
    if df is None or df.empty:
        raise ValueError(f"No historical data returned by yfinance for ticker '{ticker}'.")

    if isinstance(df.columns, pd.MultiIndex):
        if "Close" in df.columns.get_level_values(0):
            close = df["Close"].iloc[:, 0]
        else:
            close = df.iloc[:, 0]
    elif "Close" in df.columns:
        close = df["Close"]
    else:
        raise ValueError(f"'Close' column missing in yfinance response for '{ticker}'.")

    series = _normalize_series(close)
    if series.empty:
        raise ValueError(f"Normalized price series is empty for '{ticker}'.")
    return series


def fetch_mfapi_history(
    scheme_code: str,
    years: int = 5,
    timeout: int = 20,
) -> tuple[pd.Series, dict[str, Any]]:
    """Fetch mutual fund historical NAVs from api.mfapi.in (with 1-year warmup)."""
    url = f"{MFAPI_BASE_URL}/{scheme_code}"
    logger.info("Fetching NAV history from %s", url)
    response = requests.get(url, timeout=timeout)
    response.raise_for_status()
    payload = response.json()

    if payload.get("status") != "SUCCESS" or not payload.get("data"):
        raise ValueError(f"Invalid or empty response from mfapi.in for scheme {scheme_code}.")

    df = pd.DataFrame(payload["data"])
    if "date" not in df.columns or "nav" not in df.columns:
        raise ValueError(f"Unexpected mfapi.in schema for scheme {scheme_code}.")

    dates = pd.to_datetime(df["date"], format="%d-%m-%Y", errors="coerce")
    navs = pd.to_numeric(df["nav"], errors="coerce")
    raw_series = pd.Series(navs.values, index=dates).dropna()
    series = _normalize_series(raw_series)
    if series.empty:
        raise ValueError(f"Normalized NAV series is empty for scheme {scheme_code}.")

    # Keep years + 1 warmup so rolling 52W high is populated across the full 5Y window.
    cutoff = series.index.max() - pd.DateOffset(years=years + 1)
    series = series[series.index >= cutoff]
    meta = payload.get("meta", {}) if isinstance(payload.get("meta"), dict) else {}
    return series, meta


def compute_rsi_wilder(series: pd.Series, window: int = 14) -> float | None:
    """Compute Wilder's 14-day RSI on the tail of a price/NAV series."""
    if len(series) < window + 1:
        return None
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()

    last_gain = float(avg_gain.iloc[-1])
    last_loss = float(avg_loss.iloc[-1])
    if np.isnan(last_gain) or np.isnan(last_loss):
        return None
    if last_loss == 0.0:
        return 100.0 if last_gain > 0.0 else 50.0
    if last_gain == 0.0:
        return 0.0
    rs = last_gain / last_loss
    return round(100.0 - (100.0 / (1.0 + rs)), 2)


def _find_drawdown_episodes(
    drawdown: pd.Series,
    threshold_pct: float,
) -> list[int]:
    """Return positional indices where distinct drawdown episodes cross <= threshold_pct.

    Uses a hysteresis recovery band of threshold_pct / 2.0 so consecutive days
    inside the same selloff are counted as one episode.
    """
    target = -abs(threshold_pct)
    if target == 0.0:
        return []
    recovery_level = target / 2.0

    entries: list[int] = []
    in_episode = False
    for idx, value in enumerate(drawdown.to_numpy(dtype=float)):
        if np.isnan(value):
            continue
        if not in_episode and value <= target:
            entries.append(idx)
            in_episode = True
        elif in_episode and value >= recovery_level:
            in_episode = False
    return entries


def _spaced_qualifying_indices(
    drawdown: pd.Series,
    threshold_pct: float,
    min_spacing_days: int = 21,
) -> list[int]:
    """Return qualifying positions spaced by at least min_spacing_days."""
    target = -abs(threshold_pct)
    selected: list[int] = []
    last_idx = -min_spacing_days - 1
    for idx, value in enumerate(drawdown.to_numpy(dtype=float)):
        if not np.isnan(value) and value <= target and (idx - last_idx) >= min_spacing_days:
            selected.append(idx)
            last_idx = idx
    return selected


def _compute_forward_stats(
    values: np.ndarray,
    indices: list[int],
    horizon: int,
) -> tuple[float | None, float | None, float | None, int]:
    """Compute average, median, win rate (%), and count for forward returns."""
    returns: list[float] = []
    total = len(values)
    for idx in indices:
        exit_idx = idx + horizon
        if exit_idx < total and values[idx] > 0:
            pct_return = (values[exit_idx] / values[idx] - 1.0) * 100.0
            returns.append(float(pct_return))
    if not returns:
        return None, None, None, 0
    arr = np.asarray(returns, dtype=float)
    win_rate = float(np.mean(arr > 0.0) * 100.0)
    return (
        round(float(np.mean(arr)), 2),
        round(float(np.median(arr)), 2),
        round(win_rate, 1),
        len(returns),
    )


def analyze_asset_history(
    series: pd.Series,
    asset_id: str,
    *,
    history_years: int = 5,
    week_52_calendar_days: int = 365,
    dma_window: int = 200,
    rsi_window: int = 14,
    forward_6m_days: int = 126,
    forward_1y_days: int = 252,
    reference_threshold_pct: float | None = None,
    as_of_date: date | None = None,
) -> HistoricalMetrics:
    """Compute 52W drawdown, 5Y dip frequency, forward returns, 200-DMA, and RSI."""
    cleaned = _normalize_series(series)
    if as_of_date is not None:
        cleaned = cleaned[cleaned.index <= pd.Timestamp(as_of_date)]
    if cleaned.empty:
        raise ValueError(f"No price data available for asset '{asset_id}'.")

    last_ts = cleaned.index.max()
    current_price = float(cleaned.iloc[-1])

    # Rolling 52-week high over full available history (including warmup year).
    rolling_52w_high = cleaned.rolling(f"{week_52_calendar_days}D", min_periods=1).max()
    high_52w = float(rolling_52w_high.iloc[-1])
    drawdown_pct = (current_price / high_52w - 1.0) * 100.0

    # Restrict historical frequency & forward-return evaluation strictly to the 5Y window.
    window_start = last_ts - pd.DateOffset(years=history_years)
    eval_mask = cleaned.index >= window_start
    eval_series = cleaned[eval_mask]
    eval_drawdown = ((cleaned / rolling_52w_high - 1.0) * 100.0)[eval_mask]

    if reference_threshold_pct is not None and reference_threshold_pct < 0:
        ref_threshold = float(reference_threshold_pct)
    elif drawdown_pct < 0:
        ref_threshold = float(drawdown_pct)
    else:
        # At all-time/52W high with no explicit threshold: use -5% as neutral baseline context.
        ref_threshold = -5.0

    episodes = _find_drawdown_episodes(eval_drawdown, ref_threshold)
    days_at_or_below = float(np.mean(eval_drawdown.to_numpy(dtype=float) <= ref_threshold) * 100.0)

    values = eval_series.to_numpy(dtype=float)
    f6_avg, f6_med, f6_win, f6_cnt = _compute_forward_stats(values, episodes, forward_6m_days)
    f1_avg, f1_med, f1_win, f1_cnt = _compute_forward_stats(values, episodes, forward_1y_days)
    sample_basis = "distinct_episodes"

    # If fewer than 2 episodes have completed forward windows, fall back to monthly-spaced samples.
    if f6_cnt < 2 and f1_cnt < 2:
        spaced = _spaced_qualifying_indices(eval_drawdown, ref_threshold, min_spacing_days=21)
        if spaced:
            f6_avg, f6_med, f6_win, f6_cnt = _compute_forward_stats(values, spaced, forward_6m_days)
            f1_avg, f1_med, f1_win, f1_cnt = _compute_forward_stats(values, spaced, forward_1y_days)
            sample_basis = "monthly_samples"

    if len(cleaned) >= dma_window:
        dma_200 = float(cleaned.iloc[-dma_window:].mean())
        dist_200dma = (current_price / dma_200 - 1.0) * 100.0
        dma_200_rounded: float | None = round(dma_200, 4)
        dist_200dma_rounded: float | None = round(dist_200dma, 2)
    else:
        dma_200_rounded = None
        dist_200dma_rounded = None

    rsi_14 = compute_rsi_wilder(cleaned, window=rsi_window)

    return HistoricalMetrics(
        asset_id=asset_id,
        as_of_date=last_ts.date().isoformat(),
        current_price=round(current_price, 4),
        high_52w=round(high_52w, 4),
        drawdown_pct=round(drawdown_pct, 2),
        reference_threshold_pct=round(ref_threshold, 2),
        history_start_date=eval_series.index.min().date().isoformat(),
        data_points=len(eval_series),
        dip_episode_count_5y=len(episodes),
        days_at_or_below_pct_5y=round(days_at_or_below, 1),
        forward_sample_basis=sample_basis,
        fwd_6m_avg_pct=f6_avg,
        fwd_6m_median_pct=f6_med,
        fwd_6m_win_rate_pct=f6_win,
        fwd_6m_count=f6_cnt,
        fwd_1y_avg_pct=f1_avg,
        fwd_1y_median_pct=f1_med,
        fwd_1y_win_rate_pct=f1_win,
        fwd_1y_count=f1_cnt,
        dma_200=dma_200_rounded,
        dist_from_200dma_pct=dist_200dma_rounded,
        rsi_14=rsi_14,
    )
