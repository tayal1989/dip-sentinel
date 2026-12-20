"""AI Investment Sizing Advisor with Gemini primary, Ollama local, and rule-based fallback."""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass
from typing import Any

import requests

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class Recommendation:
    """Structured deployment sizing recommendation for one triggered asset."""

    asset_id: str
    suggested_amount_inr: int
    action_label: str
    deployment_style: str  # e.g., "Immediate", "Staggered Tranches", "FX Convert", "Hold / SIP Only"
    rationale: str
    provider_used: str
    estimated_usd: float | None = None


def _parse_json_object(raw_text: str) -> dict[str, Any]:
    """Extract and parse JSON object from an LLM response (handles fenced markdown)."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            raise
        parsed = json.loads(match.group(0))
    if not isinstance(parsed, dict):
        raise ValueError("AI response JSON root must be an object.")
    return parsed


def _build_prompt(
    triggered_alerts: list[dict[str, Any]],
    plan_config: dict[str, Any],
    fx_context: dict[str, Any] | None,
) -> str:
    """Construct the structured prompt evaluated by Gemini or Ollama."""
    payload = {
        "plan": {
            "name": plan_config.get("name", "2027 Deployment Plan"),
            "total_target_budget_inr": plan_config.get("total_target_budget_inr", 1200000),
            "remittance_platform": plan_config.get("remittance_platform", "IndMoney"),
        },
        "fx_context": fx_context,
        "triggered_assets": [
            {
                "asset_id": alert["asset"]["id"],
                "name": alert["asset"]["name"],
                "category": alert["asset"].get("category"),
                "currency": alert["asset"].get("currency", "INR"),
                "triggered_rules": alert["triggered_labels"],
                "remaining_pool_inr": alert["asset"].get("remaining_pool_inr", 0),
                "base_pool_inr": alert["asset"].get("base_pool_inr", 0),
                "alert_only": bool(alert["asset"].get("alert_only", False)),
                "explicit_target_amounts_inr": [
                    t.get("suggested_amount_inr", 0)
                    for t in alert.get("triggered_targets", [])
                    if t.get("suggested_amount_inr", 0) > 0
                ],
                "notes": alert["asset"].get("notes", ""),
                "historical_metrics": alert["metrics"].to_dict(),
            }
            for alert in triggered_alerts
        ],
    }

    return (
        "You are a disciplined, data-driven portfolio sizing analyst helping evaluate market dips "
        "against a personal Indian investor's ₹12L 2027 deployment plan.\n\n"
        "Strict rules:\n"
        "1. Respect every asset constraint in `notes` and `alert_only`.\n"
        "   - For non-FX assets where `alert_only` is true (e.g., Quant Small Cap lumpsum blocked, or Nifty barometer), "
        "set `suggested_amount_inr` to 0 and explain clearly.\n"
        "2. Never exceed `remaining_pool_inr` for any asset.\n"
        "3. For QQQM explicit price targets ($262 / $245), honor the tranche amount (₹70,000 each, capped at remaining pool).\n"
        "4. Evaluate each dip against its 5-year dip episode frequency, 6M/1Y average & median forward returns, "
        "win rate, distance from 200-DMA, and 14-day RSI.\n"
        "5. For FX (`usdinr`), DO NOT return 0 when INR strengthens: recommend a specific `suggested_amount_inr` "
        "to convert from INR into USD on IndMoney out of `fx_context.target_pool_remaining_inr` (never exceeding it), "
        "reference both interbank USDINR=X and estimated bank remittance rate (+1% buffer), and state the approximate "
        "USD amount received.\n"
        "6. Keep `rationale` to 2–3 concise, factual sentences citing historical stats and whether to deploy immediately "
        "or stagger into tranches.\n"
        "7. Informational analysis only — do not claim to be a licensed financial advisor.\n\n"
        "Return ONLY valid JSON matching this exact shape:\n"
        "{\n"
        '  "recommendations": [\n'
        "    {\n"
        '      "asset_id": "<id>",\n'
        '      "suggested_amount_inr": 0,\n'
        '      "action_label": "Short 2-5 word action",\n'
        '      "deployment_style": "Immediate | Staggered Tranches | FX Convert | Hold / SIP Only",\n'
        '      "rationale": "2-3 concise sentences citing historical metrics."\n'
        "    }\n"
        "  ]\n"
        "}\n\n"
        f"DATA:\n{json.dumps(payload, indent=2)}"
    )


def _format_inr(amount: int) -> str:
    """Format integer INR amount using Indian digit grouping (e.g., ₹1,40,000)."""
    sign = "-" if amount < 0 else ""
    s = str(abs(int(amount)))
    if len(s) <= 3:
        return f"{sign}₹{s}"
    last_three = s[-3:]
    rest = s[:-3]
    groups: list[str] = []
    while len(rest) > 2:
        groups.append(rest[-2:])
        rest = rest[:-2]
    if rest:
        groups.append(rest)
    groups.reverse()
    return f"{sign}₹{','.join(groups)},{last_three}"


def _compute_estimated_usd(
    amount_inr: int,
    category: str,
    fx_context: dict[str, Any] | None,
) -> float | None:
    """Estimate USD received after applying the remittance markup rate."""
    if amount_inr <= 0 or category not in {"fx", "us_etf"} or not fx_context:
        return None
    remit_rate = fx_context.get("remittance_rate")
    if not remit_rate or float(remit_rate) <= 0:
        return None
    return round(amount_inr / float(remit_rate), 2)


def _enforce_constraints(
    raw_rec: dict[str, Any],
    alert: dict[str, Any],
    provider_label: str,
    fx_context: dict[str, Any] | None = None,
) -> Recommendation:
    """Clamp AI sizing output to configured pool & alert-only rules."""
    asset = alert["asset"]
    asset_id = asset["id"]
    category = str(asset.get("category", ""))
    is_fx = category == "fx"
    remaining = max(0, int(asset.get("remaining_pool_inr", 0)))
    if is_fx and fx_context:
        remaining = max(0, int(fx_context.get("target_pool_remaining_inr", remaining)))
    alert_only = bool(asset.get("alert_only", False))

    try:
        suggested = int(round(float(raw_rec.get("suggested_amount_inr", 0))))
    except (TypeError, ValueError):
        suggested = 0

    if alert_only and not is_fx:
        suggested = 0
    else:
        suggested = max(0, min(suggested, remaining))

    # Round non-zero suggestions neatly to nearest ₹1,000 unless capped at remaining pool.
    if suggested > 0 and suggested < remaining and suggested >= 1000:
        suggested = int(round(suggested / 1000.0) * 1000)
        suggested = min(suggested, remaining)

    est_usd = _compute_estimated_usd(suggested, category, fx_context)

    if is_fx and suggested > 0:
        usd_suffix = f" → ~${est_usd:,.0f}" if est_usd is not None else ""
        default_action = f"Convert {_format_inr(suggested)}{usd_suffix}"
    elif alert_only and not is_fx:
        default_action = "Alert Only (No Top-Up)"
    elif suggested > 0:
        default_action = f"Deploy {_format_inr(suggested)}"
    else:
        default_action = "Hold / Wait"

    action_label = str(raw_rec.get("action_label") or default_action).strip()
    deployment_style = str(
        raw_rec.get("deployment_style")
        or ("FX Convert" if is_fx else ("Hold / SIP Only" if alert_only else "Staggered Tranches"))
    ).strip()
    rationale = str(raw_rec.get("rationale") or "").strip()
    if not rationale:
        return _build_single_rule_fallback(alert, provider_label, fx_context=fx_context)

    return Recommendation(
        asset_id=asset_id,
        suggested_amount_inr=suggested,
        action_label=action_label,
        deployment_style=deployment_style,
        rationale=rationale,
        provider_used=provider_label,
        estimated_usd=est_usd,
    )


def _build_single_rule_fallback(
    alert: dict[str, Any],
    provider_label: str = "Rule-Based Fallback",
    fx_context: dict[str, Any] | None = None,
) -> Recommendation:
    """Deterministic fallback recommendation for a single triggered asset."""
    asset = alert["asset"]
    metrics = alert["metrics"]
    asset_id = asset["id"]
    category = asset.get("category", "")
    remaining = max(0, int(asset.get("remaining_pool_inr", 0)))
    alert_only = bool(asset.get("alert_only", False))

    win_1y = f"{metrics.fwd_1y_win_rate_pct:.0f}%" if metrics.fwd_1y_win_rate_pct is not None else "N/A"
    avg_1y = f"{metrics.fwd_1y_avg_pct:+.1f}%" if metrics.fwd_1y_avg_pct is not None else "N/A"
    dma_text = (
        f"{metrics.dist_from_200dma_pct:+.1f}% vs 200-DMA"
        if metrics.dist_from_200dma_pct is not None
        else "200-DMA unavailable"
    )
    episodes_text = f"{metrics.dip_episode_count_5y} comparable dip(s) in 5Y"

    if category == "fx":
        remit_rate = fx_context.get("remittance_rate") if fx_context else None
        platform = (fx_context or {}).get("platform", "IndMoney")
        fx_pool = max(0, int((fx_context or {}).get("target_pool_remaining_inr", 0)))
        price = metrics.current_price
        dd = abs(metrics.drawdown_pct)

        if fx_pool > 0:
            if price <= 90.0 or dd >= 3.0:
                fx_fraction = 0.50
            elif price <= 91.0 or dd >= 2.0:
                fx_fraction = 0.35
            elif price <= 91.5 or dd >= 1.0:
                fx_fraction = 0.25
            else:
                fx_fraction = 0.0
            raw_conv = int(fx_pool * fx_fraction)
            conv_inr = min(fx_pool, int(round(raw_conv / 1000.0) * 1000)) if raw_conv >= 1000 else raw_conv
        else:
            fx_fraction = 0.0
            conv_inr = 0

        est_usd = _compute_estimated_usd(conv_inr, category, fx_context)
        rate_note = (
            f"Interbank USD/INR is ₹{price:.2f} (est. remittance ~₹{remit_rate:.2f} with +1% buffer). "
            if remit_rate is not None
            else f"Interbank USD/INR is ₹{price:.2f}. "
        )
        if conv_inr > 0:
            usd_note = f" (~${est_usd:,.0f} USD)" if est_usd is not None else ""
            action_label = f"Convert {_format_inr(conv_inr)} → ~${est_usd:,.0f}" if est_usd is not None else f"Convert {_format_inr(conv_inr)}"
            conv_sentence = (
                f"Convert {_format_inr(conv_inr)}{usd_note} — ~{int(fx_fraction * 100)}% of your remaining "
                f"{_format_inr(fx_pool)} QQQM pool — into USD on {platform} to pre-fund upcoming tranches."
            )
        else:
            action_label = "Wait to Convert FX"
            conv_sentence = f"Hold off on converting INR→USD on {platform} until a stronger pullback."

        return Recommendation(
            asset_id=asset_id,
            suggested_amount_inr=conv_inr,
            action_label=action_label,
            deployment_style="FX Convert",
            rationale=(
                f"{rate_note}Seen in {episodes_text} ({dma_text}). "
                f"{conv_sentence} (Generated by rule-based fallback.)"
            ),
            provider_used=provider_label,
            estimated_usd=est_usd,
        )

    if alert_only:
        return Recommendation(
            asset_id=asset_id,
            suggested_amount_inr=0,
            action_label="Keep Existing SIP Only",
            deployment_style="Hold / SIP Only",
            rationale=(
                f"Drawdown of {metrics.drawdown_pct:.2f}% ({episodes_text}; {dma_text}; "
                f"1Y avg {avg_1y}, win rate {win_1y}). "
                "Lumpsum/top-ups are disabled per your plan rules — continue your existing monthly SIP as scheduled. "
                "(Generated by rule-based fallback.)"
            ),
            provider_used=provider_label,
        )

    # Check explicit tranche target amounts first (e.g., QQQM $262 / $245).
    target_amounts = [
        int(t.get("suggested_amount_inr", 0))
        for t in alert.get("triggered_targets", [])
        if t.get("suggested_amount_inr", 0) > 0
    ]
    if target_amounts:
        suggested = min(sum(target_amounts), remaining)
        est_usd = _compute_estimated_usd(suggested, category, fx_context)
        style = "Immediate" if (metrics.dist_from_200dma_pct is not None and metrics.dist_from_200dma_pct <= 0) else "Staggered Tranches"
        return Recommendation(
            asset_id=asset_id,
            suggested_amount_inr=suggested,
            action_label=f"Deploy {_format_inr(suggested)} Tranche",
            deployment_style=style,
            rationale=(
                f"Explicit target hit at {metrics.drawdown_pct:.2f}% from 52W high ({episodes_text}; {dma_text}). "
                f"Historical 1Y forward return averages {avg_1y} ({win_1y} win rate); "
                f"execute the planned tranche via IndMoney. (Generated by rule-based fallback.)"
            ),
            provider_used=provider_label,
            estimated_usd=est_usd,
        )

    # Tier-based % sizing of remaining pool.
    dd = abs(metrics.drawdown_pct)
    if dd >= 15.0:
        fraction = 0.60
        style = "Immediate"
    elif dd >= 10.0:
        fraction = 0.40
        style = "Staggered Tranches"
    elif dd >= 5.0:
        fraction = 0.25
        style = "Staggered Tranches"
    else:
        fraction = 0.0
        style = "Hold / Wait"

    raw_amt = int(remaining * fraction)
    suggested = min(remaining, int(round(raw_amt / 1000.0) * 1000)) if raw_amt >= 1000 else raw_amt
    if suggested == 0 and remaining > 0 and fraction > 0:
        suggested = remaining

    return Recommendation(
        asset_id=asset_id,
        suggested_amount_inr=suggested,
        action_label=f"Deploy {_format_inr(suggested)}" if suggested > 0 else "Hold / Wait",
        deployment_style=style,
        rationale=(
            f"Currently {metrics.drawdown_pct:.2f}% below 52W high ({episodes_text}; {dma_text}; "
            f"1Y avg {avg_1y}, win rate {win_1y}). "
            f"Sizing deploys ~{int(fraction * 100)}% of remaining {_format_inr(remaining)} pool in {style.lower()}. "
            "(Generated by rule-based fallback.)"
        ),
        provider_used=provider_label,
        estimated_usd=_compute_estimated_usd(suggested, category, fx_context),
    )


def build_rule_based_recommendations(
    triggered_alerts: list[dict[str, Any]],
    fx_context: dict[str, Any] | None = None,
    reason: str | None = None,
) -> dict[str, Recommendation]:
    """Build deterministic recommendations for every triggered alert."""
    label = f"Rule-Based Fallback ({reason})" if reason else "Rule-Based Fallback"
    return {
        alert["asset"]["id"]: _build_single_rule_fallback(alert, provider_label=label, fx_context=fx_context)
        for alert in triggered_alerts
    }


def _call_gemini(
    prompt: str,
    model_name: str,
    api_key: str,
    timeout_seconds: int,
) -> dict[str, Any]:
    """Call Google Gemini API via the official google-genai SDK."""
    from google import genai
    from google.genai import types

    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=timeout_seconds * 1000),
    )
    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.2,
            response_mime_type="application/json",
        ),
    )
    if not response.text:
        raise ValueError("Gemini returned an empty response.")
    return _parse_json_object(response.text)


def _call_ollama(
    prompt: str,
    base_url: str,
    model_name: str,
    timeout_seconds: int,
) -> dict[str, Any]:
    """Call a local Ollama instance as an optional fallback."""
    url = f"{base_url.rstrip('/')}/api/generate"
    response = requests.post(
        url,
        json={
            "model": model_name,
            "prompt": prompt,
            "format": "json",
            "stream": False,
        },
        timeout=(5, timeout_seconds),
    )
    response.raise_for_status()
    payload = response.json()
    raw_text = payload.get("response", "")
    if not raw_text:
        raise ValueError("Ollama returned an empty response.")
    return _parse_json_object(raw_text)


def _map_ai_response(
    parsed: dict[str, Any],
    triggered_alerts: list[dict[str, Any]],
    provider_label: str,
    fx_context: dict[str, Any] | None,
) -> dict[str, Recommendation]:
    """Map parsed LLM JSON back to constrained Recommendation objects."""
    raw_list = parsed.get("recommendations", [])
    by_id: dict[str, dict[str, Any]] = {}
    if isinstance(raw_list, list):
        for item in raw_list:
            if isinstance(item, dict) and item.get("asset_id"):
                by_id[str(item["asset_id"])] = item

    results: dict[str, Recommendation] = {}
    for alert in triggered_alerts:
        asset_id = alert["asset"]["id"]
        raw_rec = by_id.get(asset_id)
        if raw_rec:
            results[asset_id] = _enforce_constraints(raw_rec, alert, provider_label, fx_context=fx_context)
        else:
            logger.warning("AI response omitted asset '%s'; using rule-based fallback for it.", asset_id)
            results[asset_id] = _build_single_rule_fallback(
                alert,
                provider_label="Rule-Based Fallback (asset omitted by AI)",
                fx_context=fx_context,
            )
    return results


def generate_recommendations(
    triggered_alerts: list[dict[str, Any]],
    plan_config: dict[str, Any],
    ai_config: dict[str, Any],
    *,
    fx_context: dict[str, Any] | None = None,
    disable_ai: bool = False,
) -> tuple[dict[str, Recommendation], str]:
    """Generate sizing recommendations using Gemini -> Ollama -> rule-based fallback."""
    if not triggered_alerts:
        return {}, "None"

    if disable_ai:
        logger.info("AI disabled via flag; using rule-based fallback.")
        return build_rule_based_recommendations(triggered_alerts, fx_context, reason="AI disabled"), "Rule-Based Fallback"

    prompt = _build_prompt(triggered_alerts, plan_config, fx_context)
    timeout_seconds = int(ai_config.get("timeout_seconds", 30))

    # 1. Primary: Google Gemini API
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    gemini_model = str(ai_config.get("gemini_model", "gemini-3.5-flash-lite"))
    if gemini_key:
        try:
            logger.info("Requesting investment sizing from Gemini (%s)...", gemini_model)
            parsed = _call_gemini(prompt, gemini_model, gemini_key, timeout_seconds)
            label = f"Gemini ({gemini_model})"
            return _map_ai_response(parsed, triggered_alerts, label, fx_context), label
        except Exception as exc:
            logger.warning("Gemini API failed (%s); attempting fallback.", exc)
    else:
        logger.info("GEMINI_API_KEY not set; checking Ollama fallback.")

    # 2. Optional local fallback: Ollama
    env_ollama = os.getenv("OLLAMA_ENABLED")
    ollama_enabled = (
        env_ollama.lower() in {"1", "true", "yes"}
        if env_ollama is not None
        else bool(ai_config.get("ollama_enabled", False))
    )
    if ollama_enabled and not os.getenv("GITHUB_ACTIONS"):
        ollama_url = os.getenv("OLLAMA_URL", str(ai_config.get("ollama_url", "http://localhost:11434")))
        ollama_model = os.getenv("OLLAMA_MODEL", str(ai_config.get("ollama_model", "llama3")))
        try:
            logger.info("Requesting investment sizing from Ollama (%s at %s)...", ollama_model, ollama_url)
            parsed = _call_ollama(prompt, ollama_url, ollama_model, timeout_seconds)
            label = f"Ollama ({ollama_model})"
            return _map_ai_response(parsed, triggered_alerts, label, fx_context), label
        except Exception as exc:
            logger.warning("Ollama fallback unavailable/failed (%s); using rule-based fallback.", exc)

    # 3. Guaranteed rule-based fallback so alerts are never blocked.
    return (
        build_rule_based_recommendations(triggered_alerts, fx_context, reason="AI unavailable"),
        "Rule-Based Fallback",
    )
