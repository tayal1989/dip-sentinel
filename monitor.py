"""Dip Sentinel — Main orchestrator for drawdown, NAV dip, and FX alert monitoring."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from dotenv import load_dotenv

from ai_advisor import generate_recommendations
from history_analyzer import (
    HistoricalMetrics,
    analyze_asset_history,
    fetch_mfapi_history,
    fetch_yfinance_history,
)
from notifier import (
    build_html_email,
    build_plain_text_email,
    build_subject,
    build_telegram_message,
    send_email_alert,
    send_telegram_alert,
)

logger = logging.getLogger("dip_sentinel")
IST = ZoneInfo("Asia/Kolkata")


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def load_json_file(path: Path, default: dict[str, Any] | None = None) -> dict[str, Any]:
    """Read a JSON object from disk, optionally returning default when missing."""
    if not path.exists():
        if default is not None:
            return default
        raise FileNotFoundError(f"Required file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return data


def save_json_atomic(path: Path, data: dict[str, Any]) -> None:
    """Write JSON atomically to avoid corrupting state.json on crashes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, sort_keys=False)
            fh.write("\n")
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def fetch_series_for_asset(asset: dict[str, Any], history_years: int) -> Any:
    """Fetch price/NAV series for a configured asset."""
    source = asset.get("source")
    if source == "yfinance":
        return fetch_yfinance_history(str(asset["ticker"]), years=history_years)
    if source == "mfapi":
        series, _meta = fetch_mfapi_history(str(asset["scheme_code"]), years=history_years)
        return series
    raise ValueError(f"Unsupported asset source '{source}' for '{asset.get('id')}'.")


def evaluate_asset_triggers(
    asset: dict[str, Any],
    metrics: HistoricalMetrics,
    asset_state: dict[str, Any],
    analysis_cfg: dict[str, Any],
    *,
    force_alert: bool = False,
) -> tuple[bool, list[str], list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """Evaluate drawdown tiers and explicit price targets with hysteresis deduplication.

    Returns:
        (is_triggered, triggered_labels, triggered_targets, pending_state, recovered_state)
        - recovered_state updates state when an asset recovers above reset buffers (no alert needed).
        - pending_state is only committed when an alert notification succeeds.
    """
    tiers = sorted((float(t) for t in asset.get("drawdown_tiers_pct", [])), reverse=True)
    # e.g., [-5.0, -10.0, -15.0] (shallowest to deepest)
    is_fx = asset.get("category") == "fx"
    dd_buffer = float(
        analysis_cfg.get("fx_recovery_buffer_pct", 0.3)
        if is_fx
        else analysis_cfg.get("recovery_buffer_pct", 1.0)
    )
    target_buffer_pct = float(analysis_cfg.get("target_recovery_buffer_pct", 1.0))

    prev_tier_raw = asset_state.get("last_drawdown_tier")
    prev_tier: float | None = float(prev_tier_raw) if prev_tier_raw is not None else None
    prev_targets: list[str] = [str(t) for t in asset_state.get("triggered_targets", [])]

    current_dd = metrics.drawdown_pct
    current_price = metrics.current_price

    # 1. Hysteresis reset for previously alerted drawdown tier.
    effective_prev_tier: float | None = prev_tier
    if prev_tier is not None:
        # Step back through tiers that have recovered above (tier + dd_buffer).
        active_tiers = [t for t in tiers if t >= prev_tier]
        still_held: list[float] = []
        for t in active_tiers:
            if current_dd <= t + dd_buffer:
                still_held.append(t)
        effective_prev_tier = min(still_held) if still_held else None

    # 2. Check newly crossed deeper drawdown tiers.
    crossed_tiers = [t for t in tiers if current_dd <= t]
    deepest_crossed: float | None = min(crossed_tiers) if crossed_tiers else None

    triggered_labels: list[str] = []
    new_tier_alerted = False
    next_tier = effective_prev_tier

    if deepest_crossed is not None and (
        effective_prev_tier is None or deepest_crossed < effective_prev_tier
    ):
        triggered_labels.append(f"Drawdown {deepest_crossed:g}% tier ({current_dd:.2f}%)")
        new_tier_alerted = True
        next_tier = deepest_crossed

    # 3. Hysteresis reset & trigger check for explicit price targets.
    targets = asset.get("price_targets", [])
    target_map = {str(t["id"]): t for t in targets}
    remaining_prev_targets: list[str] = []
    for tid in prev_targets:
        t_cfg = target_map.get(tid)
        if not t_cfg:
            continue
        reset_price = float(t_cfg["price"]) * (1.0 + target_buffer_pct / 100.0)
        if current_price <= reset_price:
            remaining_prev_targets.append(tid)

    triggered_targets: list[dict[str, Any]] = []
    next_targets = list(remaining_prev_targets)
    for t_cfg in targets:
        tid = str(t_cfg["id"])
        target_price = float(t_cfg["price"])
        if current_price <= target_price and tid not in remaining_prev_targets:
            triggered_targets.append(t_cfg)
            triggered_labels.append(str(t_cfg.get("label") or f"Price target {target_price}"))
            next_targets.append(tid)

    is_triggered = new_tier_alerted or bool(triggered_targets)
    if force_alert and not is_triggered:
        is_triggered = True
        triggered_labels.append(f"Manual test alert ({current_dd:.2f}% vs 52W high)")

    recovered_state: dict[str, Any] = {
        **asset_state,
        "last_drawdown_tier": effective_prev_tier,
        "triggered_targets": remaining_prev_targets,
        "last_price": current_price,
        "last_drawdown_pct": current_dd,
        "last_checked_date": metrics.as_of_date,
    }

    pending_state: dict[str, Any] = {
        **recovered_state,
        "last_drawdown_tier": next_tier if not force_alert else effective_prev_tier,
        "triggered_targets": next_targets if not force_alert else remaining_prev_targets,
        "last_alert_date": datetime.now(IST).date().isoformat()
        if not force_alert
        else asset_state.get("last_alert_date"),
    }

    return is_triggered, triggered_labels, triggered_targets, pending_state, recovered_state


def build_fx_context(
    fx_metrics: HistoricalMetrics | None,
    fx_cfg: dict[str, Any],
    target_asset: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Compute interbank and bank-markup remittance FX rates plus target USD pool."""
    if fx_metrics is None:
        return None
    markup_pct = float(fx_cfg.get("bank_markup_pct", 1.0))
    interbank = fx_metrics.current_price
    remittance = round(interbank * (1.0 + markup_pct / 100.0), 4)
    context: dict[str, Any] = {
        "interbank_rate": round(interbank, 4),
        "markup_pct": markup_pct,
        "remittance_rate": remittance,
        "platform": str(fx_cfg.get("platform", "IndMoney")),
        "as_of_date": fx_metrics.as_of_date,
    }
    if target_asset is not None:
        context["target_asset_id"] = str(target_asset["id"])
        context["target_asset_name"] = str(target_asset.get("name", target_asset["id"]))
        context["target_pool_remaining_inr"] = max(0, int(target_asset.get("remaining_pool_inr", 0)))
    return context


def run_monitor(
    config_path: Path,
    state_path: Path,
    *,
    dry_run: bool = False,
    force_alert: bool = False,
    no_ai: bool = False,
    preview_html: Path | None = None,
) -> int:
    """Execute one full check cycle across all configured assets."""
    config = load_json_file(config_path)
    state = load_json_file(state_path, default={"last_run": None, "assets": {}})
    state.setdefault("assets", {})

    plan_cfg = config.get("plan_summary", {})
    analysis_cfg = config.get("analysis", {})
    fx_cfg = config.get("fx", {})
    ai_cfg = config.get("ai", {})
    notif_cfg = config.get("notifications", {})
    assets = config.get("assets", [])

    history_years = int(analysis_cfg.get("history_years", 5))
    week_52_days = int(analysis_cfg.get("week_52_calendar_days", 365))
    dma_window = int(analysis_cfg.get("dma_window", 200))
    rsi_window = int(analysis_cfg.get("rsi_window", 14))
    fwd_6m_days = int(analysis_cfg.get("forward_6m_trading_days", 126))
    fwd_1y_days = int(analysis_cfg.get("forward_1y_trading_days", 252))

    metrics_by_id: dict[str, HistoricalMetrics] = {}
    errors: list[str] = []

    for asset in assets:
        asset_id = str(asset["id"])
        try:
            series = fetch_series_for_asset(asset, history_years=history_years)
            metrics = analyze_asset_history(
                series,
                asset_id,
                history_years=history_years,
                week_52_calendar_days=week_52_days,
                dma_window=dma_window,
                rsi_window=rsi_window,
                forward_6m_days=fwd_6m_days,
                forward_1y_days=fwd_1y_days,
            )
            metrics_by_id[asset_id] = metrics
            logger.info(
                "%-24s | Price: %10.2f | 52W High: %10.2f | DD: %+6.2f%% | 200-DMA: %s | RSI: %s",
                asset_id,
                metrics.current_price,
                metrics.high_52w,
                metrics.drawdown_pct,
                f"{metrics.dist_from_200dma_pct:+.1f}%" if metrics.dist_from_200dma_pct is not None else "N/A",
                f"{metrics.rsi_14:.1f}" if metrics.rsi_14 is not None else "N/A",
            )
        except Exception as exc:
            msg = f"{asset_id}: {exc}"
            errors.append(msg)
            logger.exception("Failed to fetch/analyze asset '%s': %s", asset_id, exc)

    if not metrics_by_id:
        logger.error("No assets could be fetched. Aborting run.")
        return 1

    fx_pair_id = str(fx_cfg.get("pair_asset_id", "usdinr"))
    fx_target_id = str(fx_cfg.get("target_asset_id", "qqqm"))
    fx_target_asset = next((a for a in assets if str(a.get("id")) == fx_target_id), None)
    fx_context = build_fx_context(metrics_by_id.get(fx_pair_id), fx_cfg, target_asset=fx_target_asset)
    if fx_context:
        logger.info(
            "FX Context: Interbank USD/INR = ₹%.2f | Est. %s remittance (+%.1f%%) = ₹%.2f",
            fx_context["interbank_rate"],
            fx_context["platform"],
            fx_context["markup_pct"],
            fx_context["remittance_rate"],
        )

    triggered_alerts: list[dict[str, Any]] = []
    pending_states: dict[str, dict[str, Any]] = {}
    recovered_states: dict[str, dict[str, Any]] = {}

    for asset in assets:
        asset_id = str(asset["id"])
        metrics = metrics_by_id.get(asset_id)
        if metrics is None:
            continue
        asset_state = state["assets"].get(asset_id, {})
        is_trig, labels, trig_targets, pending_st, recovered_st = evaluate_asset_triggers(
            asset,
            metrics,
            asset_state,
            analysis_cfg,
            force_alert=force_alert,
        )
        recovered_states[asset_id] = recovered_st
        if is_trig:
            triggered_alerts.append(
                {
                    "asset": asset,
                    "metrics": metrics,
                    "triggered_labels": labels,
                    "triggered_targets": trig_targets,
                }
            )
            pending_states[asset_id] = pending_st

    run_ts_ist = datetime.now(IST).strftime("%Y-%m-%d %H:%M IST")
    state_changed = False

    if not triggered_alerts:
        logger.info("No new alert thresholds crossed across %d evaluated assets.", len(metrics_by_id))
        if not dry_run:
            for asset_id, rec_st in recovered_states.items():
                if state["assets"].get(asset_id) != rec_st:
                    state["assets"][asset_id] = rec_st
                    state_changed = True
            state["last_run"] = run_ts_ist
            save_json_atomic(state_path, state)
            if state_changed:
                logger.info("Updated %s with recovered tiers/last checked prices.", state_path)
        return 0 if not errors else 2

    logger.info("Triggered %d alert(s): %s", len(triggered_alerts), [a["asset"]["id"] for a in triggered_alerts])

    recommendations, provider_used = generate_recommendations(
        triggered_alerts,
        plan_cfg,
        ai_cfg,
        fx_context=fx_context,
        disable_ai=no_ai,
    )
    logger.info("Sizing recommendations generated via: %s", provider_used)

    subject = build_subject(triggered_alerts, str(notif_cfg.get("subject_prefix", "[Dip Sentinel]")))
    html_body = build_html_email(
        triggered_alerts,
        recommendations,
        provider_used,
        run_ts_ist,
        fx_context=fx_context,
    )
    text_body = build_plain_text_email(
        triggered_alerts,
        recommendations,
        provider_used,
        run_ts_ist,
        fx_context=fx_context,
    )
    telegram_text = build_telegram_message(triggered_alerts, recommendations, fx_context=fx_context)

    if preview_html is not None:
        preview_html.parent.mkdir(parents=True, exist_ok=True)
        preview_html.write_text(html_body, encoding="utf-8")
        logger.info("Wrote HTML email preview to %s", preview_html)

    email_enabled = _env_bool("EMAIL_ENABLED", bool(notif_cfg.get("email_enabled", True)))
    telegram_enabled = _env_bool("TELEGRAM_ENABLED", bool(notif_cfg.get("telegram_enabled", False)))

    any_channel_enabled = email_enabled or telegram_enabled
    any_delivery_ok = False

    if email_enabled:
        if send_email_alert(subject, html_body, text_body, dry_run=dry_run):
            any_delivery_ok = True
    else:
        logger.info("Email notifications disabled.")

    if telegram_enabled:
        if send_telegram_alert(telegram_text, dry_run=dry_run):
            any_delivery_ok = True
    else:
        logger.info("Telegram notifications disabled.")

    if dry_run:
        logger.info("[DRY RUN] Skipping state.json update.\n\n--- PLAIN TEXT ALERT ---\n%s", text_body)
        return 0

    if not any_channel_enabled or any_delivery_ok:
        for asset_id, rec_st in recovered_states.items():
            state["assets"][asset_id] = pending_states.get(asset_id, rec_st)
        state["last_run"] = run_ts_ist
        save_json_atomic(state_path, state)
        logger.info("Saved updated deduplication state to %s", state_path)
    else:
        logger.error("All enabled notification channels failed; NOT advancing alerted state so next run retries.")
        return 1

    return 0 if not errors else 2


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dip Sentinel market drawdown & FX alert monitor.")
    parser.add_argument("--config", type=Path, default=Path("config.json"), help="Path to config.json")
    parser.add_argument("--state", type=Path, default=Path("state.json"), help="Path to state.json")
    parser.add_argument("--dry-run", action="store_true", help="Do not send notifications or modify state.json")
    parser.add_argument(
        "--force-alert",
        action="store_true",
        help="Trigger alerts for all fetched assets regardless of thresholds (for testing).",
    )
    parser.add_argument("--no-ai", action="store_true", help="Skip Gemini/Ollama and use rule-based fallback.")
    parser.add_argument("--preview-html", type=Path, default=None, help="Save rendered HTML email to a file.")
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    return run_monitor(
        config_path=args.config,
        state_path=args.state,
        dry_run=args.dry_run,
        force_alert=args.force_alert,
        no_ai=args.no_ai,
        preview_html=args.preview_html,
    )


if __name__ == "__main__":
    sys.exit(main())
