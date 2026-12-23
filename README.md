# PARALLAX

A small Streamlit app that gives you a second opinion on a stock or an NBA game. You type a query, it pulls live data, and three voices weigh in: a Bull, a Bear, and a Judge who calls the shot.

The point isn't to predict the future. It's to lay out the numbers, hear both sides, and end up with a clear verdict you can actually disagree with.

## What you get

Pick a stock and you'll see:

- The current price, P/E, 52-week range, market cap, and the next earnings date.
- A 30-day price chart with a short forward projection.
- A Bull and a Bear, each writing their own short take grounded in the data.
- A Judge that reads both, weighs the numbers, and gives a verdict like `BUY NVDA` or `HOLD AAPL` along with a confidence level.
- A sidebar with a quant score, alpha factors (momentum, valuation, sentiment), a risk-adjusted outlook, recent news headlines, and the annualized volatility.

Switch to sports and you get the same shape for an NBA team: recent box scores, today's or next scheduled game, conference rank, a quant win probability, and a `LAKERS WINS` / `LAKERS LOSES` verdict from the Judge.

There's also a leaderboard page that tracks how often the Judge has actually been right (once you run the grader against finished games or next-day price moves).

A few conveniences around the edges: save any name to a **watchlist** to re-run it in one click, **share** a finished analysis as a self-contained HTML card or a plain-text summary, and set up **verdict-flip alerts** that notify you when a call changes (e.g. `BUY → SELL`) — see [Verdict-flip alerts](#verdict-flip-alerts-optional) below.

## Analysis modes (stocks)

There's a toggle with three options that changes how the analysis runs:

- **⚡ Regular** — the default. Fast, two-sentence takes from the Bull and Bear. Projections come from simple drift math.
- **🔬 Deep Dive** — same data, but the Bull and Bear write longer, multi-paragraph arguments.
- **🔮 Kronos** — swaps the simple projection for a real deep-learning forecast. It runs [Kronos](https://github.com/shiyu-coder/Kronos), an open transformer model trained on candlestick data, to predict the next few weeks of prices. That forecast drives the chart, the 1-day / 1-week / 1-month numbers, and gets handed to the Bull, Bear, and Judge to argue over.

Kronos is stocks-only (it's a candlestick model), so the option doesn't show up on the sports tab. The first time you use it, it downloads the model weights (~100 MB, one time). After that each forecast takes a few seconds. It also pulls in PyTorch, which is a large install — if you don't plan to use Kronos, the other two modes work fine without ever loading it.

## What's under the hood

| Piece | What it is |
|---|---|
| UI | Streamlit + a custom CSS file styled like a trading terminal |
| Live stock data | yfinance |
| Live NBA data | nba_api |
| News | Yahoo Finance + Google News RSS |
| LLM (debate + judge) | Gemini 2.5 Flash, with Groq gpt-oss-120b and Gemini 3.5 Flash-Lite as fallbacks |
| Neural forecast (optional) | Kronos-small, an open candlestick model (PyTorch) — only loads in Kronos mode |
| Stored predictions | Supabase (optional) |
| Email alerts | SMTP (optional) — verdict-flip notifications |

Everything quantitative — RSI, valuation score, GBM-style projections, win probability — is real math in Python. The LLMs only write the prose verdict and the back-and-forth.

> **A note on `nba_api`:** the NBA endpoints are unofficial and frequently slow or rate-limited, and they're often IP-blocked from cloud hosts (Streamlit Cloud, GitHub Actions). Calls are capped at a short timeout and fail gracefully, so a blocked endpoint shows "data unavailable" instead of hanging the app. If the NBA tab or the daily grader comes up empty in a cloud deploy, this is usually why — it works reliably from a local run.

## Running it

You'll need Python 3.11 or newer.

```bash
git clone https://github.com/SrivatsaChilla/PARALLAX_AI.git
cd PARALLAX_AI
pip install -r requirements.txt
```

The 🔮 Kronos forecast mode needs PyTorch, which is large and optional. Install it only if you want that mode:

```bash
pip install -r requirements-kronos.txt
```

Without it, everything else works — the Kronos toggle just falls back to the standard projections.

Drop a `.env` in the project root with your keys:

```env
GEMINI_API_KEY=...
GROQ_API_KEY=...
SUPABASE_URL=...        # optional, only if you want the leaderboard
SUPABASE_KEY=...        # optional

SMTP_HOST=...           # optional, only for email verdict-flip alerts
SMTP_PORT=587           # optional (defaults to 587)
SMTP_USER=...           # optional
SMTP_PASS=...           # optional (e.g. a Gmail app password)
ALERT_TO=...            # optional (defaults to SMTP_USER)
```

Then:

```bash
streamlit run app.py
```

That's it. The Supabase keys are optional — without them everything still works, the leaderboard just stays empty.

## The leaderboard (optional)

If you want to track accuracy over time, create one table in Supabase:

```sql
create table predictions (
  id uuid primary key default gen_random_uuid(),
  created_at timestamptz default now(),
  domain text not null,
  target text not null,
  llm_verdict text,
  confidence text,
  summary text,
  quant_probability double precision,
  actual_result boolean
);
```

A few columns are nice to have but not required:

```sql
alter table predictions add column if not exists event_date date;
alter table predictions add column if not exists metadata jsonb;
alter table predictions add column if not exists horizon_days int;
```

`horizon_days` records the window a stock call is judged over (defaults to 5 trading days). Logging and grading both work without it — the grader just assumes 5.

After predictions accumulate, run `python grader.py` to score the ones whose outcomes are now known. The leaderboard page reads from this table.

To grade automatically, there's a GitHub Action at `.github/workflows/grader.yml` that runs daily. For it to work, add two repository secrets on GitHub (Settings → Secrets and variables → Actions): `SUPABASE_URL` and `SUPABASE_KEY`. You can also trigger it manually from the Actions tab.

## Verdict-flip alerts (optional)

`alerts.py` watches the names on your watchlist and tells you when a verdict flips — BUY → SELL, HOLD → BUY, WINS → LOSES. It re-derives each verdict from the deterministic signal (no LLM, no cost), compares it to the verdict it last saw (kept in a local `alerts_state.json`), and emails you on a change:

```bash
python alerts.py          # check, notify on flips, remember the new verdicts
python alerts.py --dry    # check + print only — no email, no state change
```

Email goes out over SMTP when `SMTP_HOST` / `SMTP_USER` / `SMTP_PASS` / `ALERT_TO` are set (a Gmail address + [app password](https://support.google.com/accounts/answer/185833) works). Without them it just prints each flip to the console, so it's safe to run either way. The watchlist and state are local files, so run it from your machine — e.g. a cron entry every weekday after the close:

```cron
30 16 * * 1-5  cd /path/to/PARALLAX_AI && /usr/bin/python3 alerts.py >> alerts.log 2>&1
```

**Or run it in the cloud.** `python alerts.py --source supabase` skips the local watchlist and instead scans your recent Supabase predictions for any subject whose latest logged verdict flipped from the previous one — read-only, no LLM, no price fetches. The GitHub Action at `.github/workflows/alerts.yml` runs this on weekdays after the close; it needs the same `SUPABASE_URL`/`SUPABASE_KEY` secrets as the grader, plus the `SMTP_*`/`ALERT_TO` secrets to actually email (without them it just logs the flips). This catches flips between the analyses you (or the app) log, whereas the local `--source watchlist` mode actively re-derives a fresh verdict for each watched name.

## The files

- `app.py` — the Streamlit UI
- `first_agent.py` — the backend: LLM clients + debate agents, routing, the quant math (signal + conviction), news/sentiment/regime, the stock and NBA pipelines, and Supabase logging
- `kronos_engine.py` / `kronos_model/` — the Kronos forecast wrapper + vendored model (MIT)
- `grader.py` — backfills `actual_result` for past predictions
- `alerts.py` — verdict-flip notifier: re-checks your watchlist and emails on a change
- `backtest.py` — replays the price signal on historical data to measure edge
- `styles.css` — the look and feel
- `requirements.txt` — Python dependencies (`requirements-kronos.txt` for Kronos)

## What the backtest found

`backtest.py` replays the price-driven signal on historical dates and grades it against the actual forward price. The honest result: **across 5/21/63-day horizons, on both mega-caps and volatile/declining names, no price-only signal (the quant score, trend-following, or mean-reversion) beats simply buying and holding.** Directional timing of liquid stocks is close to a coin flip, and the market's drift makes "always buy" a hard baseline.

So treat PARALLAX as a **research and decision-support tool** — it gathers real data, argues both sides, and gives a transparent, calibrated verdict — not as an alpha-generating predictor. The price math has no demonstrated edge; whether the news/fundamental layer adds anything is still being measured by the live leaderboard (it can't be backtested — historical headlines aren't reconstructable).

## A note on what it is and isn't

DISCLAIMER: This is not financial advice. This is just a personal project to help me understand APIs and LLMs. The Judge's verdict is one model's read on a snapshot of public data. Use it the way you'd use any second opinion — as input, not as a decision. The projection bands and confidence numbers exist so you can sanity-check the model's certainty, not so you can trust it blindly.

## License

MIT.
