# Dip Sentinel

Automated Python 3.12 monitor for equity drawdowns, Indian mutual fund NAV dips, and USD/INR pullbacks — paired with a 5-year historical analysis engine, Gemini AI sizing recommendations (with optional Ollama & rule-based fallbacks), deduplicated alerting, Email/Telegram delivery, and a GitHub Actions schedule.

> **Disclaimer:** AI sizing suggestions and historical drawdown statistics are informational analysis based on past market data, not licensed financial advice.

## Tracked Assets (`config.json`)

| Asset / Pair | Source | Identifier | Drawdown Tiers | Explicit Targets / Plan Notes |
|---|---|---|---|---|
| **Nifty 50 Index** | yfinance | `^NSEI` | -5%, -10%, -15% | Alert-only market barometer (original ₹3L reserve reallocated below) |
| **QQQM (Invesco Nasdaq 100 ETF)** | yfinance | `QQQM` | -5%, -10%, -15% | ₹2.0L pool (₹1.4L base + ₹60K); `$262` (Tranche 2: ₹70,000), `$245` (Tranche 3: ₹70,000; remaining by 30 June) via IndMoney |
| **USD/INR Exchange Rate** | yfinance | `USDINR=X` | -1%, -2%, -3% | `₹91.50`, `₹91.00`, `₹90.00` — displays interbank + estimated +1% remittance rate for IndMoney |
| **Parag Parikh Flexi Cap Fund (Direct Growth)** | mfapi.in | `122639` | -5%, -10%, -15% | ₹2.4L pool (₹1.5L base + ₹90K) |
| **HDFC Mid-Cap Opportunities Fund (Direct Growth)** | mfapi.in | `118989` | -5%, -10%, -15% | ₹4.9L pool (₹4.0L base + ₹90K; deploy manually on dips, ₹2L by 30 June if no dip) |
| **Quant Small Cap Fund (Direct Growth)** | mfapi.in | `120828` | -5%, -10%, -15% | ₹2.1L pool (₹1.5L annual SIP + ₹60K); alert only — lumpsum blocked, keep ~₹10K monthly SIP, no top-ups |

*Note: Items #6 and #7 in the original brief both specified Quant Small Cap Fund (`120828`), so they were merged into a single entry to avoid duplicate alerts. To add a 4th mutual fund, append another `source: "mfapi"` block in `config.json` with its AMFI scheme code.*

## Project Structure

- `monitor.py` — Main orchestrator, deduplication/hysteresis state manager, CLI runner.
- `history_analyzer.py` — 5-year fetcher (`yfinance` + `api.mfapi.in`), 52W drawdown, distinct dip episode counter, 6M/1Y forward returns, 200-DMA distance, and Wilder 14-day RSI.
- `ai_advisor.py` — Google Gemini (`google-genai`, `gemini-3.5-flash-lite`) primary advisor, optional local Ollama (`llama3`) fallback, and guaranteed deterministic rule-based fallback.
- `notifier.py` — Responsive HTML + plain-text SMTP email sender and optional Telegram Bot API sender.
- `config.json` — All tickers, AMFI scheme codes, thresholds, price targets, FX markup, and remaining pool amounts.
- `state.json` — Persisted last alerted tier/target and date per asset for anti-spam deduplication.
- `.github/workflows/dip_sentinel.yml` — Runs Monday–Friday at **8:30 AM IST (03:00 UTC)** and auto-commits `state.json`.
- `tests/test_dip_sentinel.py` — Unit tests for historical math, deduplication, AI fallback/clamping, and notification rendering.

## Local Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` with your credentials, then run a dry-run test:

```bash
# Dry run (no emails sent, state.json untouched)
python monitor.py --dry-run

# Test alert rendering end-to-end with HTML preview
python monitor.py --dry-run --force-alert --no-ai --preview-html preview_email.html

# Normal run (sends alerts only if new thresholds crossed)
python monitor.py
```

## Credential Setup

### 1. Gmail App Password (Email Alerts)
1. Enable **2-Step Verification** on your Google Account.
2. Go to **Google Account → Security → App passwords** (or `myaccount.google.com/apppasswords`).
3. Generate a 16-character password for "Dip Sentinel".
4. Set `SMTP_USER` (your Gmail address), `SMTP_PASSWORD` (the 16-char App Password, no spaces), and `ALERT_EMAIL_TO`. Default `SMTP_HOST=smtp.gmail.com` and `SMTP_PORT=465` use SSL.

### 2. Google Gemini API Key (AI Sizing)
1. Visit **Google AI Studio** (`aistudio.google.com/apikey`) and create an API key.
2. Set `GEMINI_API_KEY`.
3. When running locally without `GEMINI_API_KEY`, Dip Sentinel automatically tries local **Ollama** (`http://localhost:11434`, `llama3`) if running; if both are unavailable or time out, a deterministic **rule-based fallback** kicks in so alerts are never blocked.

### 3. Telegram Alerts via Bot API (Optional)
1. Open Telegram, message **`@BotFather`**, send `/newbot`, and follow the prompts to get your **`TELEGRAM_BOT_TOKEN`**.
2. Open a chat with your newly created bot and send it any message (e.g., `/start`).
3. Find your numeric **`TELEGRAM_CHAT_ID`**:
   - Open `https://api.telegram.org/bot<YOUR_BOT_TOKEN>/getUpdates` in your browser and copy `"chat":{"id":...}`, **or** message **`@userinfobot`** in Telegram.
4. Set `TELEGRAM_ENABLED=true`, `TELEGRAM_BOT_TOKEN=...`, and `TELEGRAM_CHAT_ID=...`.
   *(Tip: To send to multiple chats, comma-separate IDs in `TELEGRAM_CHAT_ID`.)*

## GitHub Actions Setup

Push this repo to GitHub, then configure:

**Repository Secrets** (`Settings → Secrets and variables → Actions → Secrets`):
- `GEMINI_API_KEY`
- `SMTP_USER`
- `SMTP_PASSWORD`
- `ALERT_EMAIL_TO`
- `SMTP_HOST` *(optional, defaults to `smtp.gmail.com`)*
- `SMTP_PORT` *(optional, defaults to `465`)*
- `TELEGRAM_BOT_TOKEN` *(optional, if Telegram enabled)*
- `TELEGRAM_CHAT_ID` *(optional, if Telegram enabled)*

**Repository Variables** (`Settings → Secrets and variables → Actions → Variables`, optional):
- `EMAIL_ENABLED` (`true` by default)
- `TELEGRAM_ENABLED` (`false` by default)

Ensure **Workflow permissions** (`Settings → Actions → General → Workflow permissions`) allow **Read and write permissions** (the workflow YAML also explicitly declares `permissions: contents: write`).

You can manually trigger a check anytime from **Actions → Dip Sentinel Monitor → Run workflow** (with optional `dry_run` and `force_alert` toggles).

## Updating After Deploying Capital

Whenever you deploy capital (for example, QQQM Tranche 2 ₹70,000 at `$262` or part of the ₹3L Nifty Dip Reserve), decrement `remaining_pool_inr` for that asset in `config.json` (and remove completed targets if desired) so future AI sizing recommendations stay accurate.

## Running Tests

```bash
pytest -v
```
