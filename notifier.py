"""HTML Email (SMTP) and Telegram Bot API notification delivery."""

from __future__ import annotations

import html
import logging
import os
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from typing import Any

import requests

from ai_advisor import Recommendation

logger = logging.getLogger(__name__)

TELEGRAM_API_BASE = "https://api.telegram.org"
TELEGRAM_MAX_LENGTH = 4096


def format_inr(amount: int) -> str:
    """Format an integer amount in INR with Indian digit grouping."""
    sign = "-" if amount < 0 else ""
    digits = str(abs(int(amount)))
    if len(digits) <= 3:
        return f"{sign}₹{digits}"
    last_three = digits[-3:]
    rest = digits[:-3]
    groups: list[str] = []
    while len(rest) > 2:
        groups.append(rest[-2:])
        rest = rest[:-2]
    if rest:
        groups.append(rest)
    groups.reverse()
    return f"{sign}₹{','.join(groups)},{last_three}"


def format_price(value: float, currency: str, category: str = "") -> str:
    """Format asset price/NAV appropriately for INR, USD, mutual funds, and FX."""
    if category == "fx":
        return f"₹{value:.2f}"
    if currency == "USD":
        return f"${value:,.2f}"
    if category == "mutual_fund":
        return f"₹{value:,.2f}"
    return f"₹{value:,.2f}"


def _fmt_pct(value: float | None, signed: bool = True) -> str:
    if value is None:
        return "N/A"
    return f"{value:+.2f}%" if signed else f"{value:.1f}%"


def _fmt_return_block(
    avg: float | None,
    median: float | None,
    win_rate: float | None,
    count: int,
) -> str:
    if count == 0 or avg is None:
        return "Insufficient 5Y history"
    med_str = f"{median:+.1f}%" if median is not None else "N/A"
    win_str = f"{win_rate:.0f}%" if win_rate is not None else "N/A"
    return f"Avg {avg:+.1f}% | Med {med_str} | Win {win_str} (n={count})"


def build_subject(
    triggered_alerts: list[dict[str, Any]],
    subject_prefix: str = "[Dip Sentinel]",
) -> str:
    """Create a concise, scannable email subject line."""
    names = [a["asset"]["name"].split(" - ")[0].split(" (")[0] for a in triggered_alerts]
    if len(names) == 1:
        dd = triggered_alerts[0]["metrics"].drawdown_pct
        return f"{subject_prefix} {names[0]} Alert ({dd:.2f}% from 52W High)"
    summary = ", ".join(names[:3])
    if len(names) > 3:
        summary += f" +{len(names) - 3} more"
    return f"{subject_prefix} {len(names)} Dip Alerts: {summary}"


def build_html_email(
    triggered_alerts: list[dict[str, Any]],
    recommendations: dict[str, Recommendation],
    provider_used: str,
    run_timestamp_ist: str,
    *,
    fx_context: dict[str, Any] | None = None,
) -> str:
    """Render a clean, responsive inline-CSS HTML email alert."""
    summary_rows: list[str] = []
    detail_cards: list[str] = []
    total_equity_inr = 0
    total_fx_convert_inr = 0
    total_fx_convert_usd = 0.0

    for alert in triggered_alerts:
        asset = alert["asset"]
        metrics = alert["metrics"]
        rec = recommendations.get(asset["id"])
        currency = asset.get("currency", "INR")
        category = asset.get("category", "")
        rules_text = "; ".join(alert["triggered_labels"])

        current_str = format_price(metrics.current_price, currency, category)
        if category == "fx" and fx_context and fx_context.get("remittance_rate"):
            current_display = (
                f"{html.escape(current_str)}"
                f"<br><span style='font-size:11px;color:#64748b;'>"
                f"Est. remit: ₹{fx_context['remittance_rate']:.2f} (+{fx_context.get('markup_pct', 1.0):.1f}%)"
                f"</span>"
            )
        else:
            current_display = html.escape(current_str)

        high_str = format_price(metrics.high_52w, currency, category)
        dd_color = "#b91c1c" if metrics.drawdown_pct <= -10 else "#c2410c"

        if rec:
            if category == "fx" and rec.suggested_amount_inr > 0:
                total_fx_convert_inr += rec.suggested_amount_inr
                if rec.estimated_usd:
                    total_fx_convert_usd += rec.estimated_usd
                usd_sub = (
                    f"<br><span style='font-size:11px;color:#1d4ed8;'>(~${rec.estimated_usd:,.0f} USD on "
                    f"{html.escape((fx_context or {}).get('platform', 'IndMoney'))})</span>"
                    if rec.estimated_usd
                    else ""
                )
                suggested_display = (
                    f"<strong style='color:#1d4ed8;'>Convert {html.escape(format_inr(rec.suggested_amount_inr))}</strong>"
                    f"{usd_sub}"
                )
            elif rec.suggested_amount_inr > 0:
                total_equity_inr += rec.suggested_amount_inr
                usd_sub = (
                    f"<br><span style='font-size:11px;color:#64748b;'>(~${rec.estimated_usd:,.0f} USD)</span>"
                    if rec.estimated_usd
                    else ""
                )
                suggested_display = (
                    f"<strong style='color:#0f766e;'>{html.escape(format_inr(rec.suggested_amount_inr))}</strong>"
                    f"{usd_sub}"
                )
            else:
                suggested_display = f"<span style='color:#475569;'>{html.escape(rec.action_label)}</span>"
        else:
            suggested_display = "<span style='color:#64748b;'>—</span>"

        summary_rows.append(
            f"""
            <tr>
              <td style="padding:10px 12px;border-bottom:1px solid #e2e8f0;font-weight:600;color:#0f172a;">
                {html.escape(asset["name"])}
              </td>
              <td style="padding:10px 12px;border-bottom:1px solid #e2e8f0;text-align:right;color:#0f172a;">
                {current_display}
              </td>
              <td style="padding:10px 12px;border-bottom:1px solid #e2e8f0;text-align:right;color:#475569;">
                {html.escape(high_str)}
              </td>
              <td style="padding:10px 12px;border-bottom:1px solid #e2e8f0;text-align:right;font-weight:700;color:{dd_color};">
                {metrics.drawdown_pct:+.2f}%
              </td>
              <td style="padding:10px 12px;border-bottom:1px solid #e2e8f0;color:#334155;">
                {html.escape(rules_text)}
              </td>
              <td style="padding:10px 12px;border-bottom:1px solid #e2e8f0;text-align:right;">
                {suggested_display}
              </td>
            </tr>
            """
        )

        # Detail card
        basis_label = (
            "distinct dip episodes"
            if metrics.forward_sample_basis == "distinct_episodes"
            else "monthly-spaced samples"
        )
        fwd_6m_str = _fmt_return_block(
            metrics.fwd_6m_avg_pct,
            metrics.fwd_6m_median_pct,
            metrics.fwd_6m_win_rate_pct,
            metrics.fwd_6m_count,
        )
        fwd_1y_str = _fmt_return_block(
            metrics.fwd_1y_avg_pct,
            metrics.fwd_1y_median_pct,
            metrics.fwd_1y_win_rate_pct,
            metrics.fwd_1y_count,
        )
        dma_val = (
            f"{format_price(metrics.dma_200, currency, category)} ({metrics.dist_from_200dma_pct:+.2f}%)"
            if metrics.dma_200 is not None and metrics.dist_from_200dma_pct is not None
            else "N/A"
        )
        rsi_val = f"{metrics.rsi_14:.1f}" if metrics.rsi_14 is not None else "N/A"
        if category == "fx" and fx_context and fx_context.get("target_pool_remaining_inr", 0) > 0:
            pool_str = f"{format_inr(int(fx_context['target_pool_remaining_inr']))} (QQQM pool for FX)"
        elif asset.get("base_pool_inr", 0) > 0:
            pool_str = format_inr(int(asset.get("remaining_pool_inr", 0)))
        else:
            pool_str = "Watch Only"

        fx_line_html = ""
        if category == "fx" and fx_context and fx_context.get("remittance_rate"):
            conv_detail = ""
            if rec and rec.suggested_amount_inr > 0:
                usd_part = f" (~${rec.estimated_usd:,.2f} USD)" if rec.estimated_usd else ""
                conv_detail = (
                    f" &nbsp;|&nbsp; <strong>Suggested Conversion: "
                    f"{html.escape(format_inr(rec.suggested_amount_inr))}{html.escape(usd_part)}</strong>"
                )
            fx_line_html = (
                f"<div style='margin-top:8px;padding:8px 10px;background:#eff6ff;border-left:3px solid #2563eb;"
                f"font-size:12px;color:#1e3a8a;'>"
                f"<strong>Remittance Rate Context ({html.escape(fx_context.get('platform', 'IndMoney'))}):</strong> "
                f"Interbank <code>USDINR=X</code> ₹{fx_context['interbank_rate']:.2f} | "
                f"Est. Bank Rate (+{fx_context.get('markup_pct', 1.0):.1f}% markup): "
                f"<strong>₹{fx_context['remittance_rate']:.2f}</strong>{conv_detail}"
                f"</div>"
            )
        elif category == "us_etf" and fx_context and fx_context.get("remittance_rate"):
            fx_line_html = (
                f"<div style='margin-top:8px;padding:8px 10px;background:#eff6ff;border-left:3px solid #2563eb;"
                f"font-size:12px;color:#1e3a8a;'>"
                f"<strong>USD/INR Context:</strong> Interbank ₹{fx_context['interbank_rate']:.2f} | "
                f"Est. {html.escape(fx_context.get('platform', 'IndMoney'))} remittance "
                f"(+{fx_context.get('markup_pct', 1.0):.1f}%): <strong>₹{fx_context['remittance_rate']:.2f}</strong>."
                f"</div>"
            )

        rec_html = ""
        if rec:
            badge_bg = "#0f766e" if "Gemini" in rec.provider_used else ("#4f46e5" if "Ollama" in rec.provider_used else "#64748b")
            if rec.suggested_amount_inr > 0:
                usd_tag = f" (~${rec.estimated_usd:,.0f})" if rec.estimated_usd else ""
                rec_amount = f"{format_inr(rec.suggested_amount_inr)}{usd_tag}"
            else:
                rec_amount = "₹0 (Alert / Hold)"
            rec_html = f"""
            <div style="margin-top:12px;padding:12px 14px;background:#f8fafc;border:1px solid #cbd5e1;border-radius:6px;">
              <div style="margin-bottom:6px;">
                <span style="display:inline-block;padding:2px 8px;border-radius:999px;background:{badge_bg};color:#ffffff;font-size:11px;font-weight:600;">
                  {html.escape(rec.provider_used)}
                </span>
                <span style="display:inline-block;margin-left:6px;padding:2px 8px;border-radius:999px;background:#e2e8f0;color:#0f172a;font-size:11px;font-weight:600;">
                  {html.escape(rec.deployment_style)}
                </span>
                <span style="float:right;font-size:13px;font-weight:700;color:#0f766e;">
                  {html.escape(rec.action_label)} &middot; {html.escape(rec_amount)}
                </span>
              </div>
              <p style="margin:6px 0 0 0;font-size:13px;line-height:1.5;color:#1e293b;">
                {html.escape(rec.rationale)}
              </p>
            </div>
            """

        detail_cards.append(
            f"""
            <div style="margin-bottom:18px;padding:16px;border:1px solid #e2e8f0;border-radius:8px;background:#ffffff;">
              <div style="display:flex;justify-content:space-between;align-items:baseline;border-bottom:1px solid #f1f5f9;padding-bottom:8px;margin-bottom:10px;">
                <h3 style="margin:0;font-size:15px;color:#0f172a;">{html.escape(asset["name"])}</h3>
                <span style="font-size:12px;color:#64748b;">As of {html.escape(metrics.as_of_date)} &middot; Remaining Pool: <strong>{html.escape(pool_str)}</strong></span>
              </div>
              <table role="presentation" style="width:100%;border-collapse:collapse;font-size:12.5px;color:#334155;">
                <tr>
                  <td style="padding:4px 0;width:50%;"><strong>5Y Dip Frequency (&le;{metrics.reference_threshold_pct:.1f}%):</strong> {metrics.dip_episode_count_5y} episode(s) ({metrics.days_at_or_below_pct_5y:.1f}% of days)</td>
                  <td style="padding:4px 0;width:50%;"><strong>200-DMA:</strong> {html.escape(dma_val)}</td>
                </tr>
                <tr>
                  <td style="padding:4px 0;"><strong>6M Fwd Return ({html.escape(basis_label)}):</strong> {html.escape(fwd_6m_str)}</td>
                  <td style="padding:4px 0;"><strong>14-Day RSI:</strong> {html.escape(rsi_val)}</td>
                </tr>
                <tr>
                  <td style="padding:4px 0;" colspan="2"><strong>1Y Fwd Return ({html.escape(basis_label)}):</strong> {html.escape(fwd_1y_str)}</td>
                </tr>
              </table>
              <div style="margin-top:8px;font-size:12px;color:#475569;">
                <strong>Plan Note:</strong> {html.escape(asset.get("notes", "—"))}
              </div>
              {fx_line_html}
              {rec_html}
            </div>
            """
        )

    banner_parts: list[str] = []
    if total_equity_inr > 0:
        banner_parts.append(f"Deploy Today: {html.escape(format_inr(total_equity_inr))}")
    if total_fx_convert_inr > 0:
        fx_usd = f" (~${total_fx_convert_usd:,.0f} USD)" if total_fx_convert_usd > 0 else ""
        banner_parts.append(f"FX Convert (QQQM pool): {html.escape(format_inr(total_fx_convert_inr))}{html.escape(fx_usd)}")
    if banner_parts:
        total_banner = f"<span style='font-weight:700;color:#ffffff;'>{' &nbsp;|&nbsp; '.join(banner_parts)}</span>"
    else:
        total_banner = "<span style='color:#e2e8f0;'>Alert-only / monitoring update</span>"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width,initial-scale=1.0">
  <title>Dip Sentinel Alert</title>
</head>
<body style="margin:0;padding:0;background:#f1f5f9;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Helvetica,Arial,sans-serif;color:#0f172a;">
  <div style="max-width:780px;margin:20px auto;padding:0 12px;">
    <div style="background:#0f172a;color:#ffffff;padding:20px 24px;border-radius:10px 10px 0 0;">
      <div style="font-size:12px;letter-spacing:0.08em;text-transform:uppercase;color:#38bdf8;font-weight:700;">
        Dip Sentinel &middot; 2027 ₹12L Deployment Plan
      </div>
      <h1 style="margin:6px 0 4px 0;font-size:20px;">
        {len(triggered_alerts)} Threshold Alert{"s" if len(triggered_alerts) != 1 else ""} Triggered
      </h1>
      <div style="font-size:12.5px;color:#cbd5e1;">
        {html.escape(run_timestamp_ist)} &nbsp;&bull;&nbsp; Sizing Engine: {html.escape(provider_used)} &nbsp;&bull;&nbsp; {total_banner}
      </div>
    </div>

    <div style="background:#ffffff;padding:20px 24px;border:1px solid #cbd5e1;border-top:none;border-radius:0 0 10px 10px;">
      <h2 style="margin:0 0 10px 0;font-size:15px;color:#0f172a;">Summary</h2>
      <div style="overflow-x:auto;">
        <table style="width:100%;border-collapse:collapse;font-size:12.5px;margin-bottom:22px;">
          <thead>
            <tr style="background:#f8fafc;color:#475569;text-align:left;">
              <th style="padding:10px 12px;border-bottom:2px solid #cbd5e1;">Asset / Pair</th>
              <th style="padding:10px 12px;border-bottom:2px solid #cbd5e1;text-align:right;">Current Price / NAV</th>
              <th style="padding:10px 12px;border-bottom:2px solid #cbd5e1;text-align:right;">52W High</th>
              <th style="padding:10px 12px;border-bottom:2px solid #cbd5e1;text-align:right;">% Drawdown</th>
              <th style="padding:10px 12px;border-bottom:2px solid #cbd5e1;">Triggered Rule</th>
              <th style="padding:10px 12px;border-bottom:2px solid #cbd5e1;text-align:right;">AI Suggested</th>
            </tr>
          </thead>
          <tbody>
            {"".join(summary_rows)}
          </tbody>
        </table>
      </div>

      <h2 style="margin:0 0 12px 0;font-size:15px;color:#0f172a;">5-Year Historical Context &amp; AI Rationale</h2>
      {"".join(detail_cards)}

      <div style="margin-top:16px;padding:12px 14px;background:#fefce8;border:1px solid #fde047;border-radius:6px;font-size:11.5px;line-height:1.45;color:#713f12;">
        <strong>Disclaimer:</strong> AI sizing recommendations and historical drawdown statistics are informational
        analysis based on past market data and your configured rules — not licensed financial, tax, or investment advice.
        Verify live prices, FX remittance charges, and mutual fund cut-off timings before executing any transaction.
      </div>
    </div>
  </div>
</body>
</html>
"""


def build_plain_text_email(
    triggered_alerts: list[dict[str, Any]],
    recommendations: dict[str, Recommendation],
    provider_used: str,
    run_timestamp_ist: str,
    fx_context: dict[str, Any] | None = None,
) -> str:
    """Plain-text companion version of the alert email."""
    lines = [
        f"Dip Sentinel — {len(triggered_alerts)} Alert(s) Triggered ({run_timestamp_ist})",
        f"Sizing Engine: {provider_used}",
        "=" * 64,
    ]
    for alert in triggered_alerts:
        asset = alert["asset"]
        metrics = alert["metrics"]
        rec = recommendations.get(asset["id"])
        currency = asset.get("currency", "INR")
        category = asset.get("category", "")
        current_str = format_price(metrics.current_price, currency, category)
        high_str = format_price(metrics.high_52w, currency, category)
        lines.append(
            f"\n* {asset['name']} | {current_str} (52W High: {high_str}, DD: {metrics.drawdown_pct:+.2f}%)"
        )
        lines.append(f"  Rule: {'; '.join(alert['triggered_labels'])}")
        if category == "fx" and fx_context and fx_context.get("remittance_rate"):
            lines.append(
                f"  Est. Remittance (+{fx_context.get('markup_pct', 1.0):.1f}%): ₹{fx_context['remittance_rate']:.2f}"
            )
        lines.append(
            f"  5Y Dips: {metrics.dip_episode_count_5y} episode(s) | "
            f"200-DMA dist: {_fmt_pct(metrics.dist_from_200dma_pct)} | RSI-14: {metrics.rsi_14}"
        )
        if rec:
            if rec.suggested_amount_inr > 0:
                usd_part = f" (~${rec.estimated_usd:,.0f} USD)" if rec.estimated_usd else ""
                verb = "Convert" if category == "fx" else "Deploy"
                amt = f"{verb} {format_inr(rec.suggested_amount_inr)}{usd_part}"
            else:
                amt = "₹0 (Alert/SIP only)"
            lines.append(f"  Suggestion: {rec.action_label} [{amt}] ({rec.deployment_style})")
            lines.append(f"  Rationale: {rec.rationale}")
    lines.append("\nNote: Informational analysis based on historical data, not licensed financial advice.")
    return "\n".join(lines)


def build_telegram_message(
    triggered_alerts: list[dict[str, Any]],
    recommendations: dict[str, Recommendation],
    fx_context: dict[str, Any] | None = None,
) -> str:
    """Build a concise HTML-formatted alert suitable for Telegram Bot API."""
    lines = [f"<b>Dip Sentinel: {len(triggered_alerts)} alert(s) triggered</b>"]
    for alert in triggered_alerts:
        asset = alert["asset"]
        metrics = alert["metrics"]
        rec = recommendations.get(asset["id"])
        currency = asset.get("currency", "INR")
        category = asset.get("category", "")
        short_name = asset["name"].split(" - ")[0].split(" (")[0]
        price_str = format_price(metrics.current_price, currency, category)
        line = (
            f"• <b>{html.escape(short_name)}</b>: {html.escape(price_str)} "
            f"({metrics.drawdown_pct:+.1f}% vs 52W)"
        )
        if category == "fx" and fx_context and fx_context.get("remittance_rate"):
            line += f" | Remit ~₹{fx_context['remittance_rate']:.2f}"
        if rec:
            if rec.suggested_amount_inr > 0:
                usd_part = f" (~${rec.estimated_usd:,.0f})" if rec.estimated_usd else ""
                if category == "fx":
                    line += f" → <b>Convert {html.escape(format_inr(rec.suggested_amount_inr))}{html.escape(usd_part)}</b>"
                else:
                    line += f" → <b>Deploy {html.escape(format_inr(rec.suggested_amount_inr))}{html.escape(usd_part)}</b>"
            else:
                line += f" → {html.escape(rec.action_label)}"
        lines.append(line)
    lines.append("<i>Check email for full 5Y stats &amp; AI rationale. (Info only, not financial advice.)</i>")
    message = "\n".join(lines)
    if len(message) > TELEGRAM_MAX_LENGTH:
        message = message[: TELEGRAM_MAX_LENGTH - 3] + "..."
    return message


def send_email_alert(
    subject: str,
    html_body: str,
    text_body: str,
    *,
    dry_run: bool = False,
) -> bool:
    """Send HTML + plain-text email via SMTP (Gmail App Password)."""
    smtp_host = os.getenv("SMTP_HOST", "smtp.gmail.com").strip()
    smtp_port = int(os.getenv("SMTP_PORT", "465").strip())
    smtp_user = os.getenv("SMTP_USER", "").strip()
    smtp_password = os.getenv("SMTP_PASSWORD", "").strip()
    recipients_raw = os.getenv("ALERT_EMAIL_TO", smtp_user).strip()
    recipients = [r.strip() for r in recipients_raw.split(",") if r.strip()]

    if dry_run:
        logger.info("[DRY RUN] Would send email '%s' to %s", subject, recipients or "<unset>")
        return True

    if not smtp_user or not smtp_password or not recipients:
        logger.error("Email credentials missing (SMTP_USER / SMTP_PASSWORD / ALERT_EMAIL_TO).")
        return False

    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"] = smtp_user
    msg["To"] = ", ".join(recipients)
    msg.attach(MIMEText(text_body, "plain", "utf-8"))
    msg.attach(MIMEText(html_body, "html", "utf-8"))

    try:
        if smtp_port == 465:
            with smtplib.SMTP_SSL(smtp_host, smtp_port, timeout=20) as server:
                server.login(smtp_user, smtp_password)
                server.sendmail(smtp_user, recipients, msg.as_string())
        else:
            with smtplib.SMTP(smtp_host, smtp_port, timeout=20) as server:
                server.ehlo()
                server.starttls()
                server.ehlo()
                server.login(smtp_user, smtp_password)
                server.sendmail(smtp_user, recipients, msg.as_string())
        logger.info("Email alert sent to %s", ", ".join(recipients))
        return True
    except Exception as exc:
        logger.exception("Failed to send email alert: %s", exc)
        return False


def send_telegram_alert(
    message: str,
    *,
    dry_run: bool = False,
) -> bool:
    """Send concise HTML alert via Telegram Bot API."""
    bot_token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_ids_raw = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    chat_ids = [cid.strip() for cid in chat_ids_raw.split(",") if cid.strip()]

    if dry_run:
        logger.info(
            "[DRY RUN] Would send Telegram alert to chat_id(s) %s:\n%s",
            chat_ids or "<unset>",
            message,
        )
        return True

    if not bot_token or not chat_ids:
        logger.error("Telegram credentials missing (TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID).")
        return False

    url = f"{TELEGRAM_API_BASE}/bot{bot_token}/sendMessage"
    all_ok = True
    for chat_id in chat_ids:
        try:
            response = requests.post(
                url,
                json={
                    "chat_id": chat_id,
                    "text": message,
                    "parse_mode": "HTML",
                    "disable_web_page_preview": True,
                },
                timeout=20,
            )
            response.raise_for_status()
            payload = response.json()
            if not payload.get("ok"):
                logger.error("Telegram API returned error for chat_id %s: %s", chat_id, payload)
                all_ok = False
            else:
                logger.info("Telegram alert sent to chat_id %s.", chat_id)
        except Exception as exc:
            logger.exception("Failed to send Telegram alert to chat_id %s: %s", chat_id, exc)
            all_ok = False
    return all_ok
