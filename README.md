# EDGE//ANALYST

A real-time, multi-agent financial intelligence platform powered by AI debate. Built with Streamlit, Gemini 2.5 Flash, Groq/Llama 4, and live market data.

![Python](https://img.shields.io/badge/Python-3.11+-blue?logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.38+-red?logo=streamlit)
![License](https://img.shields.io/badge/License-MIT-green)

## What It Does

EDGE//ANALYST runs a **live AI debate** between Bull and Bear agents on any stock or NBA team, then a Judge agent synthesizes a final verdict backed by real quantitative data.

### Equities Mode
- Fetches **live market data** via `yfinance` (price, P/E, 52-week range, market cap, analyst consensus)
- Computes **real technical indicators**: RSI-14 (momentum), valuation score, analyst sentiment
- Generates **drift-based projections** (1-day, 1-week, 1-year) using Geometric Brownian Motion
- Two debate rounds + final judge ruling with confidence score

### Sports Mode (NBA)
- Pulls **live team stats** from `nba_api` (standings, game logs, win/loss streaks)
- Calculates **win probability** using logistic regression on team performance metrics
- Bull vs. Bear debate on game outcomes

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Frontend | Streamlit + custom CSS (Bloomberg terminal aesthetic) |
| Primary LLM | Groq (Llama 4 Scout) — fast primary generation |
| Debate LLM | Gemini 2.5 Flash → Groq fallback |
| Market Data | yfinance (equities), nba_api (sports) |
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
│  │ call_debate_agent() × 4 (Bull/Bear rounds)  ││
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

- 🔄 **Live AI Debate** — Bull vs. Bear with 2-round rebuttals
- 📊 **Real Technical Analysis** — RSI-14, valuation scores, volatility (not LLM guesses)
- 📈 **GBM Projections** — Drift-based price estimates using historical volatility
- ⚡ **Depth Toggle** — Regular (fast, 2-sentence) vs. Deep Dive (comprehensive)
- 🏀 **NBA Mode** — Win probability + team analysis with live standings
- 📱 **Responsive** — Works on desktop, iPad, and iPhone
- 🔁 **3-Tier Fallback** — Gemini 2.5 Flash → Groq Llama 4 → Gemini 2.0 Flash
- 📋 **Prediction Leaderboard** — Track past calls with Supabase

## License

MIT
