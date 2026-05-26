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

## What's under the hood

| Piece | What it is |
|---|---|
| UI | Streamlit + a custom CSS file styled like a trading terminal |
| Live stock data | yfinance |
| Live NBA data | nba_api |
| News | Yahoo Finance + Google News RSS |
| LLM (debate + judge) | Gemini 2.5 Flash, with Groq Llama 4 and Gemini 2.0 Flash as fallbacks |
| Stored predictions | Supabase (optional) |

Everything quantitative — RSI, valuation score, GBM-style projections, win probability — is real math in Python. The LLMs only write the prose verdict and the back-and-forth.

## Running it

You'll need Python 3.11 or newer.

```bash
git clone https://github.com/SrivatsaChilla/PARALLAX_AI.git
cd PARALLAX_AI
pip install -r requirements.txt
```

Drop a `.env` in the project root with your keys:

```env
GEMINI_API_KEY=...
GROQ_API_KEY=...
SUPABASE_URL=...        # optional, only if you want the leaderboard
SUPABASE_KEY=...        # optional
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

Two columns are nice to have but not required:

```sql
alter table predictions add column if not exists event_date date;
alter table predictions add column if not exists metadata jsonb;
```

After predictions accumulate, run `python grader.py` to score the ones whose outcomes are now known. The leaderboard page reads from this table.

## The files

- `app.py` — the Streamlit UI
- `first_agent.py` — data fetching, the quant math, the Bull/Bear/Judge prompts, Supabase logging
- `grader.py` — backfills `actual_result` for past predictions
- `styles.css` — the look and feel
- `requirements.txt` — Python dependencies

## A note on what it is and isn't

DISCLAIMER: This is not financial advice. This is just a personal project to help me understand APIs and LLMs. The Judge's verdict is one model's read on a snapshot of public data. Use it the way you'd use any second opinion — as input, not as a decision. The projection bands and confidence numbers exist so you can sanity-check the model's certainty, not so you can trust it blindly.

## License

MIT.
