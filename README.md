# PARALLAX

A real-time, multi-agent financial intelligence platform powered by independent AI analyst agents. Built with Streamlit, Gemini 2.5 Flash, Groq/Llama 4, and live market data.

![Python](https://img.shields.io/badge/Python-3.11+-blue?logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.38+-red?logo=streamlit)
![License](https://img.shields.io/badge/License-MIT-green)

## What It Does

PARALLAX runs independent **Bull** and **Bear** analyses on any stock or NBA team, then a Judge agent synthesizes a final verdict backed by real quantitative data.

### Equities Mode
- Fetches **live market data** via `yfinance` (price, P/E, 52-week range, market cap, analyst consensus)
- Pulls **recent catalyst headlines** from Yahoo Finance / Google News RSS, including macro and geopolitical queries
- Computes **real technical indicators**: RSI-14 (momentum), valuation score, analyst sentiment
- Generates **drift-based projections** (1-day, 1-week, 1-year) using Geometric Brownian Motion
- Independent Bull/Bear analyses + final judge ruling with confidence score

### Sports Mode (NBA)
- Pulls **live team stats** from `nba_api` (standings, game logs, win/loss streaks)
- Finds the next scheduled game, opponent, recent opponent form, and NBA catalyst headlines
- Calculates **win probability** using logistic regression on team/opponent performance metrics
- Independent Bull/Bear analyses on game outcomes

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Frontend | Streamlit + custom CSS (Bloomberg terminal aesthetic) |
| Primary LLM | Groq (Llama 4 Scout) — fast primary generation |
| Debate LLM | Gemini 2.5 Flash → Groq fallback |
| Market Data | yfinance (equities), nba_api (sports) |
| News/Catalysts | yfinance news + Google News RSS |
| Database | Supabase (prediction logging + leaderboard) |
| Quant Engine | pandas, numpy, scikit-learn |

## Setup

### 1. Clone & Install
```bash
git clone https://github.com/YOUR_USERNAME/edge-analyst.git
cd edge-analyst
pip install -r requirements.txt
```

### 2. Environment Variables
Create a `.env` file:
```env
GEMINI_API_KEY=your_gemini_api_key
GROQ_API_KEY=your_groq_api_key
SUPABASE_URL=your_supabase_project_url
SUPABASE_KEY=your_supabase_anon_key
```

### 3. Run
```bash
streamlit run app.py
```

### 4. Supabase Schema
Minimum table:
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

Optional columns for better sports grading and auditability:
```sql
alter table predictions add column if not exists event_date date;
alter table predictions add column if not exists metadata jsonb;
```

The app will still log predictions if these optional columns are missing.

## Architecture

```
┌─────────────────────────────────────────────────┐
│  Streamlit Frontend (app.py + styles.css)        │
│  ┌──────────┐  ┌──────────┐  ┌───────────────┐ │
│  │ Mode     │  │ Depth    │  │ Suggestion    │ │
│  │ Toggle   │  │ Toggle   │  │ Chips         │ │
│  └──────────┘  └──────────┘  └───────────────┘ │
├─────────────────────────────────────────────────┤
│  Backend Intelligence (first_agent.py)           │
│  ┌─────────────────────────────────────────────┐│
│  │ route_query() → resolve domain + subject    ││
│  ├─────────────────────────────────────────────┤│
│  │ prepare_*_context() → fetch live data       ││
│  │   └─ compute_technicals() → RSI, GBM, etc. ││
│  ├─────────────────────────────────────────────┤│
│  │ call_debate_agent() × 2 (Bull/Bear analyses)││
│  │   └─ Gemini 2.5 → Groq → Gemini 2.0       ││
│  ├─────────────────────────────────────────────┤│
│  │ run_*_judge() → final verdict + confidence  ││
│  └─────────────────────────────────────────────┘│
├─────────────────────────────────────────────────┤
│  Data Layer                                      │
│  yfinance │ nba_api │ Supabase                   │
└─────────────────────────────────────────────────┘
```

## Features

- 🔄 **Independent AI Analysts** — Bull and Bear analyses with neutral Judge synthesis
- 📊 **Real Technical Analysis** — RSI-14, valuation scores, volatility (not LLM guesses)
- 📰 **Catalyst Awareness** — recent company, macro, geopolitical, and NBA injury/lineup headlines
- 📈 **GBM Projections** — Drift-based price estimates using historical volatility
- ⚡ **Depth Toggle** — Regular (fast, 2-sentence) vs. Deep Dive (comprehensive)
- 🏀 **NBA Mode** — Win probability + team analysis with live standings
- 📱 **Responsive** — Works on desktop, iPad, and iPhone
- 🔁 **3-Tier Fallback** — Gemini 2.5 Flash → Groq Llama 4 → Gemini 2.0 Flash
- 📋 **Prediction Leaderboard** — Track past calls with Supabase

## License

MIT
