"""Unit tests for Dip Sentinel core logic."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import ai_advisor  # noqa: E402
import history_analyzer  # noqa: E402
import monitor  # noqa: E402
import notifier  # noqa: E402


def _make_synthetic_series_with_two_dips() -> pd.Series:
    """Create ~6 years of business-day prices with two clean -12% dip episodes and recoveries."""
    dates = pd.bdate_range("2020-01-01", periods=1550)
    prices = np.full(len(dates), 100.0, dtype=float)

    # Gradual drift up to establish base, then two clear V-shaped dips that recover well.
    for i in range(len(dates)):
        prices[i] = 100.0 + i * 0.02

    # Episode 1 around index 400: -12% dip for 20 days, then recover
    base1 = prices[399]
    for offset in range(20):
        prices[400 + offset] = base1 * 0.88
    for offset in range(20, 40):
        prices[400 + offset] = base1 * (0.88 + 0.008 * (offset - 19))

    # Episode 2 around index 900: -14% dip for 15 days, then recover
    base2 = prices[899]
    for offset in range(15):
        prices[900 + offset] = base2 * 0.86
    for offset in range(15, 35):
        prices[900 + offset] = base2 * (0.86 + 0.01 * (offset - 14))

    # Current pullback at tail: -7% off 52W high
    tail_high = prices[-200:-10].max()
    for offset in range(1, 11):
        prices[-offset] = tail_high * 0.93

    return pd.Series(prices, index=dates)


def test_config_json_valid_and_has_required_assets() -> None:
    cfg = monitor.load_json_file(PROJECT_ROOT / "config.json")
    asset_ids = [a["id"] for a in cfg["assets"]]
    assert asset_ids == [
        "nifty_50",
        "qqqm",
        "usdinr",
        "parag_parikh_flexi_cap",
        "hdfc_mid_cap",
        "quant_small_cap",
    ]
    by_id = {a["id"]: a for a in cfg["assets"]}
    assert by_id["nifty_50"]["base_pool_inr"] == 0
    assert by_id["nifty_50"]["alert_only"] is True
    assert by_id["parag_parikh_flexi_cap"]["base_pool_inr"] == 240000
    assert by_id["hdfc_mid_cap"]["base_pool_inr"] == 490000
    assert by_id["quant_small_cap"]["base_pool_inr"] == 210000
    assert by_id["qqqm"]["base_pool_inr"] == 200000
    assert by_id["parag_parikh_flexi_cap"]["scheme_code"] == "122639"
    assert by_id["hdfc_mid_cap"]["scheme_code"] == "118989"
    assert by_id["quant_small_cap"]["scheme_code"] == "120828"
    assert by_id["quant_small_cap"]["alert_only"] is True
    assert [t["price"] for t in by_id["qqqm"]["price_targets"]] == [262.0, 245.0]
    assert [t["price"] for t in by_id["usdinr"]["price_targets"]] == [91.5, 91.0, 90.0]
    assert sum(a["base_pool_inr"] for a in cfg["assets"]) == 1140000


def test_analyze_asset_history_episodes_and_technicals() -> None:
    series = _make_synthetic_series_with_two_dips()
    metrics = history_analyzer.analyze_asset_history(series, "test_asset")

    assert metrics.drawdown_pct == pytest.approx(-7.0, abs=0.1)
    assert metrics.dip_episode_count_5y >= 2
    assert metrics.fwd_6m_count >= 1
    assert metrics.fwd_1y_count >= 1
    assert metrics.fwd_1y_avg_pct is not None and metrics.fwd_1y_avg_pct > 0
    assert metrics.dma_200 is not None
    assert metrics.dist_from_200dma_pct is not None
    assert metrics.rsi_14 is not None and 0.0 <= metrics.rsi_14 <= 100.0


def test_compute_rsi_wilder_edge_cases() -> None:
    dates = pd.bdate_range("2025-01-01", periods=30)
    up = pd.Series(np.linspace(100, 130, 30), index=dates)
    down = pd.Series(np.linspace(130, 100, 30), index=dates)
    short = pd.Series(np.linspace(100, 105, 5), index=dates[:5])

    assert history_analyzer.compute_rsi_wilder(up, 14) == 100.0
    assert history_analyzer.compute_rsi_wilder(down, 14) == 0.0
    assert history_analyzer.compute_rsi_wilder(short, 14) is None


def test_fetch_mfapi_history_parses_dates_and_navs() -> None:
    fake_payload = {
        "status": "SUCCESS",
        "meta": {"scheme_code": 120828, "scheme_name": "Quant Small Cap Fund - Direct Plan - Growth"},
        "data": [
            {"date": "18-12-2026", "nav": "250.50"},
            {"date": "17-12-2026", "nav": "255.00"},
            {"date": "16-12-2026", "nav": "260.00"},
        ],
    }
    mock_resp = MagicMock()
    mock_resp.json.return_value = fake_payload
    mock_resp.raise_for_status.return_value = None

    with patch("history_analyzer.requests.get", return_value=mock_resp):
        series, meta = history_analyzer.fetch_mfapi_history("120828", years=5)

    assert meta["scheme_code"] == 120828
    assert len(series) == 3
    assert series.index.is_monotonic_increasing
    assert series.iloc[-1] == pytest.approx(250.50)


def _dummy_metrics(asset_id: str, price: float, high: float, dd: float) -> history_analyzer.HistoricalMetrics:
    return history_analyzer.HistoricalMetrics(
        asset_id=asset_id,
        as_of_date="2026-12-18",
        current_price=price,
        high_52w=high,
        drawdown_pct=dd,
        reference_threshold_pct=dd,
        history_start_date="2021-12-18",
        data_points=1250,
        dip_episode_count_5y=4,
        days_at_or_below_pct_5y=12.5,
        forward_sample_basis="distinct_episodes",
        fwd_6m_avg_pct=8.4,
        fwd_6m_median_pct=7.9,
        fwd_6m_win_rate_pct=75.0,
        fwd_6m_count=4,
        fwd_1y_avg_pct=16.2,
        fwd_1y_median_pct=15.0,
        fwd_1y_win_rate_pct=100.0,
        fwd_1y_count=4,
        dma_200=high * 0.96,
        dist_from_200dma_pct=-2.5,
        rsi_14=36.5,
    )


def test_deduplication_and_hysteresis_state_transitions() -> None:
    asset = {
        "id": "nifty_50",
        "category": "equity_index",
        "drawdown_tiers_pct": [-5, -10, -15],
        "price_targets": [],
    }
    analysis_cfg = {"recovery_buffer_pct": 1.0, "fx_recovery_buffer_pct": 0.3, "target_recovery_buffer_pct": 1.0}

    # 1. Crosses -5% tier -> triggers
    trig, labels, _, pending, _ = monitor.evaluate_asset_triggers(
        asset, _dummy_metrics("nifty_50", 94.0, 100.0, -6.0), {}, analysis_cfg
    )
    assert trig is True
    assert pending["last_drawdown_tier"] == -5.0
    assert "Drawdown -5% tier" in labels[0]

    # 2. Stays flat at -6.2% -> suppressed
    trig2, _, _, _, _ = monitor.evaluate_asset_triggers(
        asset, _dummy_metrics("nifty_50", 93.8, 100.0, -6.2), pending, analysis_cfg
    )
    assert trig2 is False

    # 3. Mild bounce to -4.5% (within 1% buffer above -5%) -> does NOT reset
    trig3, _, _, _, rec3 = monitor.evaluate_asset_triggers(
        asset, _dummy_metrics("nifty_50", 95.5, 100.0, -4.5), pending, analysis_cfg
    )
    assert trig3 is False
    assert rec3["last_drawdown_tier"] == -5.0

    # 4. Full recovery to -3.5% -> resets tier to None
    trig4, _, _, _, rec4 = monitor.evaluate_asset_triggers(
        asset, _dummy_metrics("nifty_50", 96.5, 100.0, -3.5), pending, analysis_cfg
    )
    assert trig4 is False
    assert rec4["last_drawdown_tier"] is None

    # 5. Drops straight to -10.5% -> triggers -10% tier
    trig5, _, _, pending5, _ = monitor.evaluate_asset_triggers(
        asset, _dummy_metrics("nifty_50", 89.5, 100.0, -10.5), pending, analysis_cfg
    )
    assert trig5 is True
    assert pending5["last_drawdown_tier"] == -10.0

    # 6. Recovers to -8.0% (> -9.0% reset for -10%, still <= -4.0% for -5%) -> steps back to -5.0
    trig6, _, _, _, rec6 = monitor.evaluate_asset_triggers(
        asset, _dummy_metrics("nifty_50", 92.0, 100.0, -8.0), pending5, analysis_cfg
    )
    assert trig6 is False
    assert rec6["last_drawdown_tier"] == -5.0


def test_price_target_trigger_and_reset() -> None:
    asset = {
        "id": "qqqm",
        "category": "us_etf",
        "drawdown_tiers_pct": [-5, -10, -15],
        "price_targets": [
            {"id": "qqqm_262", "price": 262.0, "label": "Tranche 2 ($262)", "suggested_amount_inr": 70000}
        ],
    }
    analysis_cfg = {"recovery_buffer_pct": 1.0, "target_recovery_buffer_pct": 1.0}

    trig, labels, targets, pending, _ = monitor.evaluate_asset_triggers(
        asset, _dummy_metrics("qqqm", 261.0, 270.0, -3.33), {}, analysis_cfg
    )
    assert trig is True
    assert targets[0]["id"] == "qqqm_262"
    assert pending["triggered_targets"] == ["qqqm_262"]
    assert "Tranche 2 ($262)" in labels

    # Still below target -> suppressed
    trig2, _, _, _, _ = monitor.evaluate_asset_triggers(
        asset, _dummy_metrics("qqqm", 260.0, 270.0, -3.7), pending, analysis_cfg
    )
    assert trig2 is False

    # Recover > 262 * 1.01 = 264.62 -> reset
    _, _, _, _, rec3 = monitor.evaluate_asset_triggers(
        asset, _dummy_metrics("qqqm", 266.0, 270.0, -1.48), pending, analysis_cfg
    )
    assert rec3["triggered_targets"] == []


def test_ai_advisor_clamps_constraints_and_fallbacks(monkeypatch: pytest.MonkeyPatch) -> None:
    alerts = [
        {
            "asset": {
                "id": "qqqm",
                "name": "QQQM",
                "category": "us_etf",
                "currency": "USD",
                "remaining_pool_inr": 140000,
                "base_pool_inr": 140000,
                "alert_only": False,
                "notes": "IndMoney",
            },
            "metrics": _dummy_metrics("qqqm", 260.0, 280.0, -7.14),
            "triggered_labels": ["Tranche 2 ($262)"],
            "triggered_targets": [{"id": "qqqm_262", "price": 262.0, "suggested_amount_inr": 70000}],
        },
        {
            "asset": {
                "id": "quant_small_cap",
                "name": "Quant Small Cap Fund - Direct Growth",
                "category": "mutual_fund",
                "currency": "INR",
                "remaining_pool_inr": 150000,
                "base_pool_inr": 150000,
                "alert_only": True,
                "notes": "Lumpsum blocked; SIP only.",
            },
            "metrics": _dummy_metrics("quant_small_cap", 240.0, 270.0, -11.11),
            "triggered_labels": ["Drawdown -10% tier (-11.11%)"],
            "triggered_targets": [],
        },
    ]
    fx_ctx = {"interbank_rate": 91.2, "markup_pct": 1.0, "remittance_rate": 92.112, "platform": "IndMoney"}

    # Test rule-based fallback
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("OLLAMA_ENABLED", "false")
    recs, provider = ai_advisor.generate_recommendations(alerts, {}, {}, fx_context=fx_ctx)
    assert provider == "Rule-Based Fallback"
    assert recs["qqqm"].suggested_amount_inr == 70000
    assert recs["quant_small_cap"].suggested_amount_inr == 0

    # Test Gemini clamping (hallucinated overspend & alert_only violation)
    fake_gemini_json = {
        "recommendations": [
            {
                "asset_id": "qqqm",
                "suggested_amount_inr": 999999,
                "action_label": "Deploy big",
                "deployment_style": "Immediate",
                "rationale": "Strong historical recovery.",
            },
            {
                "asset_id": "quant_small_cap",
                "suggested_amount_inr": 50000,
                "action_label": "Top up",
                "deployment_style": "Immediate",
                "rationale": "Dip opportunity.",
            },
        ]
    }
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    with patch("ai_advisor._call_gemini", return_value=fake_gemini_json):
        recs2, provider2 = ai_advisor.generate_recommendations(
            alerts, {}, {"gemini_model": "gemini-3.5-flash-lite"}, fx_context=fx_ctx
        )
    assert provider2 == "Gemini (gemini-3.5-flash-lite)"
    assert recs2["qqqm"].suggested_amount_inr == 140000  # clamped to remaining pool
    assert recs2["quant_small_cap"].suggested_amount_inr == 0  # forced to 0 for alert_only


def test_ai_advisor_ollama_fallback_when_gemini_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    alerts = [
        {
            "asset": {
                "id": "nifty_50",
                "name": "Nifty 50 Index",
                "category": "equity_index",
                "currency": "INR",
                "remaining_pool_inr": 300000,
                "base_pool_inr": 300000,
                "alert_only": False,
                "notes": "Dip reserve",
            },
            "metrics": _dummy_metrics("nifty_50", 23000.0, 25000.0, -8.0),
            "triggered_labels": ["Drawdown -5% tier (-8.00%)"],
            "triggered_targets": [],
        }
    ]
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    monkeypatch.setenv("OLLAMA_ENABLED", "true")
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)

    fake_ollama = {
        "recommendations": [
            {
                "asset_id": "nifty_50",
                "suggested_amount_inr": 75000,
                "action_label": "Deploy ₹75,000",
                "deployment_style": "Staggered Tranches",
                "rationale": "4 dips in 5Y with 100% 1Y win rate.",
            }
        ]
    }
    with (
        patch("ai_advisor._call_gemini", side_effect=RuntimeError("timeout")),
        patch("ai_advisor._call_ollama", return_value=fake_ollama),
    ):
        recs, provider = ai_advisor.generate_recommendations(alerts, {}, {"ollama_enabled": True})

    assert provider == "Ollama (llama3)"
    assert recs["nifty_50"].suggested_amount_inr == 75000


def test_notifier_formatting_and_dry_run() -> None:
    assert notifier.format_inr(0) == "₹0"
    assert notifier.format_inr(70000) == "₹70,000"
    assert notifier.format_inr(140000) == "₹1,40,000"
    assert notifier.format_inr(1200000) == "₹12,00,000"

    alerts = [
        {
            "asset": {
                "id": "usdinr",
                "name": "USD/INR Exchange Rate <Safe>",
                "category": "fx",
                "currency": "INR",
                "remaining_pool_inr": 0,
                "base_pool_inr": 0,
                "alert_only": True,
                "notes": "Convert via IndMoney",
            },
            "metrics": _dummy_metrics("usdinr", 91.2, 93.0, -1.94),
            "triggered_labels": ["FX Target ₹91.50"],
            "triggered_targets": [],
        }
    ]
    fx_ctx = {
        "interbank_rate": 91.2,
        "markup_pct": 1.0,
        "remittance_rate": 92.112,
        "platform": "IndMoney",
        "target_asset_id": "qqqm",
        "target_pool_remaining_inr": 200000,
    }
    recs = ai_advisor.build_rule_based_recommendations(alerts, fx_context=fx_ctx)
    assert recs["usdinr"].suggested_amount_inr == 50000  # 25% of ₹2L at ₹91.20 (<= ₹91.50 / -1.94%)
    assert recs["usdinr"].estimated_usd == pytest.approx(50000 / 92.112, abs=0.05)

    html_out = notifier.build_html_email(alerts, recs, "Rule-Based Fallback", "2026-12-20 08:30 IST", fx_context=fx_ctx)
    assert "Asset / Pair" in html_out
    assert "₹92.11" in html_out
    assert "Convert ₹50,000" in html_out
    assert "FX Convert (QQQM pool): ₹50,000" in html_out
    assert "Deploy Today:" not in html_out  # FX conversion not double-counted as equity deployment
    assert "&lt;Safe&gt;" in html_out  # HTML escaped
    assert "not licensed financial" in html_out

    tg_out = notifier.build_telegram_message(alerts, recs, fx_context=fx_ctx)
    assert "Remit ~₹92.11" in tg_out
    assert "Convert ₹50,000" in tg_out
    assert "&lt;Safe&gt;" in tg_out  # HTML escaped for Telegram parse_mode=HTML
    assert notifier.send_email_alert("Test", html_out, "text", dry_run=True) is True
    assert notifier.send_telegram_alert(tg_out, dry_run=True) is True


def test_ai_advisor_fx_clamps_to_target_qqqm_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    alerts = [
        {
            "asset": {
                "id": "usdinr",
                "name": "USD/INR Exchange Rate",
                "category": "fx",
                "currency": "INR",
                "remaining_pool_inr": 0,
                "base_pool_inr": 0,
                "alert_only": True,
                "notes": "IndMoney FX",
            },
            "metrics": _dummy_metrics("usdinr", 90.0, 96.0, -6.25),
            "triggered_labels": ["FX Target ₹90.00"],
            "triggered_targets": [],
        }
    ]
    fx_ctx = {
        "interbank_rate": 90.0,
        "markup_pct": 1.0,
        "remittance_rate": 90.9,
        "platform": "IndMoney",
        "target_asset_id": "qqqm",
        "target_pool_remaining_inr": 200000,
    }
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    fake_gemini = {
        "recommendations": [
            {
                "asset_id": "usdinr",
                "suggested_amount_inr": 350000,
                "action_label": "Convert ₹3.5L",
                "deployment_style": "FX Convert",
                "rationale": "Strong INR pullback.",
            }
        ]
    }
    with patch("ai_advisor._call_gemini", return_value=fake_gemini):
        recs, _ = ai_advisor.generate_recommendations(alerts, {}, {}, fx_context=fx_ctx)
    assert recs["usdinr"].suggested_amount_inr == 200000  # clamped to QQQM remaining pool
    assert recs["usdinr"].estimated_usd == pytest.approx(200000 / 90.9, abs=0.05)


def test_send_telegram_alert_posts_to_bot_api(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:ABC")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "111,222")
    mock_resp = MagicMock()
    mock_resp.raise_for_status.return_value = None
    mock_resp.json.return_value = {"ok": True}

    with patch("notifier.requests.post", return_value=mock_resp) as mock_post:
        ok = notifier.send_telegram_alert("<b>Hello</b>", dry_run=False)

    assert ok is True
    assert mock_post.call_count == 2
    first_call = mock_post.call_args_list[0]
    assert first_call.args[0] == "https://api.telegram.org/bot123:ABC/sendMessage"
    assert first_call.kwargs["json"]["chat_id"] == "111"
    assert first_call.kwargs["json"]["parse_mode"] == "HTML"
