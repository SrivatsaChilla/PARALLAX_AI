import json
import os
import re
import random
import time
import builtins
from typing import Optional
from datetime import date, datetime, timezone
import calendar

# Safe print wrapper — prevents OSError when Streamlit detaches stdout
_original_print = builtins.print
def _safe_print(*args, **kwargs):
    try:
        _original_print(*args, **kwargs)
    except OSError:
        pass
builtins.print = _safe_print


import numpy as np
from sklearn.linear_model import LogisticRegression

import yfinance as yf
from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai import errors as genai_errors
from groq import Groq, RateLimitError as GroqRateLimitError

from supabase import create_client
from nba_api.stats.static import teams as nba_teams_static
from nba_api.stats.endpoints import scoreboardv2, teamgamelog

load_dotenv()

# ─── MODELS & CLIENTS ───
GROQ_MODEL        = "meta-llama/llama-4-scout-17b-16e-instruct"
GEMINI_MODEL      = "gemini-2.0-flash"
GEMINI_DEBATE_MODEL = "gemini-2.5-flash"

gemini_client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))
_groq_key = os.environ.get("GROQ_API_KEY")
groq_client = Groq(api_key=_groq_key) if _groq_key else None

_sb_url = os.environ.get("SUPABASE_URL")
_sb_key = os.environ.get("SUPABASE_KEY")
supabase_client = create_client(_sb_url, _sb_key) if (_sb_url and _sb_key) else None

_response_cache: dict = {}


# ─── LLM ABSTRACTION ───
def _call_groq(prompt, max_tokens, temperature):
    resp = groq_client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens, temperature=temperature,
    )
    return resp.choices[0].message.content


def _call_gemini(prompt, max_tokens, temperature):
    for attempt in range(3):
        try:
            return gemini_client.models.generate_content(
                model=GEMINI_MODEL, contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=temperature, max_output_tokens=max_tokens),
            )
        except genai_errors.ClientError as e:
            if e.code == 429 and attempt < 2:
                wait = 15 * (2 ** attempt) * (1 + random.uniform(-0.2, 0.2))
                print(f"   ⚠️ Gemini 429. Retrying in {wait:.0f}s...")
                time.sleep(wait)
            else:
                raise


def generate(prompt: str, max_tokens: int = 400, temperature: float = 0.4) -> str:
    """Unified LLM: cache → Groq (primary) → Gemini (fallback)."""
    if prompt in _response_cache:
        print("   💾 Cache hit — skipping API call.")
        return _response_cache[prompt]

    if groq_client:
        try:
            print("   ⚡ Using Groq (primary)...")
            text = _call_groq(prompt, max_tokens, temperature)
            _response_cache[prompt] = text
            return text
        except (GroqRateLimitError, Exception) as e:
            print(f"   ⚠️ Groq error ({e}) — falling back to Gemini...")

    print("   🔵 Using Gemini (fallback)...")
    text = _call_gemini(prompt, max_tokens, temperature).text
    _response_cache[prompt] = text
    return text


def _parse_llm_json(text: str) -> dict:
    """Extract JSON object from LLM response."""
    m = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', text, re.DOTALL)
    if m:
        return json.loads(m.group(1))
    m = re.search(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', text, re.DOTALL)
    if m:
        return json.loads(m.group(0))
    raise ValueError("No JSON found in LLM response")


# ─── SUPABASE TRUTH LOOP ───
def log_prediction(domain: str, target: str, llm_verdict: str,
                   confidence: str = None, summary: str = None,
                   quant_probability: float = None) -> None:
    """Push a prediction row to Supabase. Fails silently if not configured."""
    if not supabase_client:
        print("   ⚠️ Supabase not configured — skipping prediction log.")
        return
    row = {
        "domain": domain,
        "target": target,
        "llm_verdict": llm_verdict,
        "confidence": confidence,
        "summary": summary,
        "quant_probability": quant_probability,
    }
    try:
        supabase_client.table("predictions").insert(row).execute()
        print(f"   📝 Prediction logged to Supabase ({domain}/{target})")
    except Exception as e:
        print(f"   ⚠️ Supabase insert failed: {e}")


# ─── QUANT ENGINE ───
def calculate_win_probability(team_stats: dict, opponent_stats: dict) -> float:
    """
    Deterministic win-probability estimate using Logistic Regression.

    Takes recent performance stats for both teams and returns a float
    probability (0.0–1.0) that the *team* beats the *opponent*.

    Features used:
      - avg_pts:   average points scored (last N games)
      - win_pct:   win percentage (0.0–1.0)
      - home:      1 if playing at home, else 0

    The model is trained on a small synthetic calibration set that
    encodes common-sense priors (higher scoring + higher win-pct +
    home-court ≈ higher chance of winning). Swap this out for a
    real historical dataset later.
    """
    # ── Synthetic training data (seed the priors) ──
    # Columns: pts_diff, win_pct_diff, home_advantage
    np.random.seed(42)
    n_samples = 200
    pts_diff   = np.random.normal(0, 8, n_samples)      # pts margin
    wpct_diff  = np.random.normal(0, 0.15, n_samples)    # win-pct margin
    home       = np.random.randint(0, 2, n_samples).astype(float)

    # Label: 1 = team wins.  Weighted combo + noise.
    logit = 0.12 * pts_diff + 3.0 * wpct_diff + 0.35 * home
    prob  = 1 / (1 + np.exp(-logit))
    labels = (prob > np.random.rand(n_samples)).astype(int)

    X_train = np.column_stack([pts_diff, wpct_diff, home])
    model = LogisticRegression(max_iter=300, random_state=42)
    model.fit(X_train, labels)

    # ── Build feature vector from live stats ──
    t_pts  = team_stats.get("avg_pts", 105)
    o_pts  = opponent_stats.get("avg_pts", 105)
    t_wpct = team_stats.get("win_pct", 0.50)
    o_wpct = opponent_stats.get("win_pct", 0.50)
    home_flag = float(team_stats.get("home", 0))

    X_live = np.array([[t_pts - o_pts, t_wpct - o_wpct, home_flag]])
    win_prob = float(model.predict_proba(X_live)[0][1])

    print(f"   🧮 Quant Engine → Win Probability: {win_prob:.2%}")
    return round(win_prob, 4)


# ─── DEBATE AGENTS (Gemini 2.5 Flash → Groq fallback) ───
def call_debate_agent(prompt: str, label: str, max_tokens: int = 512,
                      depth_mode: str = "regular") -> str:
    """Fire a debate-agent prompt. Tries Gemini 2.5 Flash first for quality,
    falls back to Groq (Llama 4) if Gemini is rate-limited."""
    if depth_mode == "deep":
        max_tokens = max(max_tokens, 1500)
        temp = 0.6
    else:
        temp = 0.5

    # ── Try Gemini 2.5 Flash (preferred for debate quality) ──
    for attempt in range(2):
        try:
            resp = gemini_client.models.generate_content(
                model=GEMINI_DEBATE_MODEL, contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=temp, max_output_tokens=max_tokens),
            )
            text = resp.text
            print(f"   ✅ {label} responded via Gemini ({depth_mode}, {max_tokens}tok).")
            return text
        except genai_errors.ClientError as e:
            if e.code == 429:
                if attempt == 0:
                    print(f"   ⚠️ {label} Gemini 429 — falling back to Groq...")
                    break  # fall through to Groq
                else:
                    break
            else:
                raise

    # ── Fallback: Groq (Llama 4) ──
    if groq_client:
        try:
            print(f"   🔄 {label} using Groq fallback...")
            resp = groq_client.chat.completions.create(
                model=GROQ_MODEL,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens, temperature=temp,
            )
            text = resp.choices[0].message.content
            print(f"   ✅ {label} responded via Groq ({depth_mode}, {max_tokens}tok).")
            return text
        except Exception as e:
            print(f"   ⚠️ {label} Groq also failed: {e}")

    # ── Last resort: Gemini 2.0 Flash (different model, different quota) ──
    try:
        print(f"   🔄 {label} trying Gemini 2.0 Flash as last resort...")
        resp = gemini_client.models.generate_content(
            model=GEMINI_MODEL, contents=prompt,
            config=types.GenerateContentConfig(
                temperature=temp, max_output_tokens=max_tokens),
        )
        text = resp.text
        print(f"   ✅ {label} responded via Gemini 2.0 Flash.")
        return text
    except Exception as e:
        print(f"   ❌ {label} all providers failed: {e}")
        return f"[{label} unavailable — all API providers exhausted]"


# ─── ROUTING (zero-API-cost keyword matching) ───

# NBA teams: lowercase nicknames + cities
NBA_NICKNAMES = [
    "Lakers", "Celtics", "Warriors", "Knicks", "Nets", "Heat", "Bulls",
    "Bucks", "Sixers", "76ers", "Raptors", "Magic", "Hawks", "Hornets",
    "Pistons", "Cavaliers", "Cavs", "Pacers", "Wizards", "Clippers",
    "Suns", "Nuggets", "Thunder", "Blazers", "Jazz", "Timberwolves",
    "Spurs", "Rockets", "Grizzlies", "Pelicans", "Mavericks", "Mavs",
    "Kings", "Phoenix",
]
NBA_EXTRA = {
    "nba", "basketball", "playoff", "playoffs",
    "series", "game 1", "game 2", "game 3", "game 4", "game 5", "game 6", "game 7",
    "over/under", "over under", "spread", "moneyline", "bet", "wager",
    "los angeles", "boston", "golden state", "new york", "brooklyn", "miami",
    "chicago", "milwaukee", "philadelphia", "toronto", "orlando", "atlanta",
    "charlotte", "detroit", "cleveland", "indiana", "washington", "oklahoma city",
    "portland", "utah", "minnesota", "san antonio", "houston", "memphis",
    "new orleans", "dallas", "sacramento", "phoenix", "denver",
}

COMPANY_TO_TICKER = {
    "nvidia": "NVDA", "nvda": "NVDA", "apple": "AAPL", "aapl": "AAPL",
    "tesla": "TSLA", "tsla": "TSLA", "microsoft": "MSFT", "msft": "MSFT",
    "google": "GOOGL", "alphabet": "GOOGL", "googl": "GOOGL",
    "amazon": "AMZN", "amzn": "AMZN", "meta": "META",
    "netflix": "NFLX", "nflx": "NFLX", "amd": "AMD",
    "intel": "INTC", "intc": "INTC", "palantir": "PLTR", "pltr": "PLTR",
    "coinbase": "COIN", "coin": "COIN", "uber": "UBER",
    "airbnb": "ABNB", "abnb": "ABNB", "spotify": "SPOT", "spot": "SPOT",
    "shopify": "SHOP", "shop": "SHOP",
}

STOCKS_KEYWORDS = {
    "stock", "stocks", "share", "shares", "buy", "sell", "invest",
    "earnings", "market cap", "pe ratio", "dividend", "portfolio",
    "ticker", "nyse", "nasdaq", "s&p", "bull", "bear", "short",
    "price target", "analyst", "revenue", "profit",
}


def route_query(user_query: str) -> dict:
    """Classify query into sports / stocks / out_of_scope using keywords."""
    q = user_query.lower()

    # Sports — check nicknames first (extracts clean subject)
    for nick in NBA_NICKNAMES:
        if nick.lower() in q:
            return {"domain": "sports", "subject": nick, "confidence": 0.95}
    if any(kw in q for kw in NBA_EXTRA):
        return {"domain": "sports", "subject": "NBA", "confidence": 0.80}

    # Stocks — company names, raw tickers, keywords
    for name, ticker in COMPANY_TO_TICKER.items():
        if name in q:
            return {"domain": "stocks", "subject": ticker, "confidence": 0.85}

    # Common English words that look like tickers but aren't
    TICKER_BLACKLIST = {
        "AI", "AM", "PM", "GDP", "NASA", "USA", "CEO", "IPO", "ETF",
        "NFL", "MLB", "NHL", "NCAA", "ESPN", "THE", "AND", "FOR",
        "HOW", "WHO", "WHAT", "WHEN", "WHY", "ARE", "CAN", "HAS",
        "HIS", "HER", "NOT", "BUT", "ALL", "NEW", "NOW", "OLD",
        "ANY", "TOP", "BIG", "WIN", "WILL", "YES", "NBA",
    }

    # Only match explicit uppercase tickers if they're known or pass validation
    if any(kw in q for kw in STOCKS_KEYWORDS):
        ticker_match = re.search(r'\b([A-Z]{2,5})\b', user_query)
        if ticker_match:
            candidate = ticker_match.group(1)
            if (candidate not in TICKER_BLACKLIST
                    and candidate.lower() not in STOCKS_KEYWORDS
                    and candidate.lower() not in NBA_EXTRA):
                return {"domain": "stocks", "subject": candidate, "confidence": 0.85}
        return {"domain": "stocks", "subject": "UNKNOWN", "confidence": 0.70}

    # Last resort: check for standalone uppercase tickers (must be known)
    ticker_match = re.search(r'\b([A-Z]{2,5})\b', user_query)
    if ticker_match:
        candidate = ticker_match.group(1)
        if (candidate in COMPANY_TO_TICKER.values()
                and candidate not in TICKER_BLACKLIST):
            return {"domain": "stocks", "subject": candidate, "confidence": 0.85}

    return {"domain": "out_of_scope", "subject": "", "confidence": 1.0}


def resolve_ticker(subject: str) -> str:
    """Validate / resolve a ticker symbol via yfinance search."""
    if subject == subject.upper() and len(subject) <= 5:
        return subject
    print(f"   🔍 '{subject}' looks like a name — searching for ticker...")
    try:
        quotes = yf.Search(subject, max_results=1).quotes
        if quotes:
            ticker = quotes[0].get("symbol", subject)
            print(f"   ✅ Resolved to ticker: {ticker}")
            return ticker
    except Exception as e:
        print(f"   ⚠️ Ticker search failed: {e}")
    return subject.upper()


# ─── STOCKS: COMPOSABLE PIECES ───

def compute_technicals(stock, info: dict) -> dict:
    """Calculate REAL technical indicators from yfinance data.
    Returns alpha_factors (0-100 ints) and projections (formatted % strings).
    Everything here is deterministic math — no LLM involved."""

    result = {
        "alpha_factors": {"valuation": 50, "momentum": 50, "sentiment": 50},
        "projections": {"one_day": "N/A", "one_week": "N/A", "one_year": "N/A"},
        "rsi_14": 50.0,
        "volatility_30d": 0.0,
        "annualized_vol": 0.0,
    }

    # ── Fetch 1 year of history for robust calculations ──
    try:
        hist_1y = stock.history(period="1y")
    except Exception:
        return result

    if hist_1y.empty or len(hist_1y) < 20:
        return result

    closes = hist_1y["Close"].values

    # ── 1) RSI-14 → Momentum Score (0-100) ──
    deltas = np.diff(closes)
    gains = np.where(deltas > 0, deltas, 0)
    losses = np.where(deltas < 0, -deltas, 0)

    window = 14
    if len(gains) >= window:
        avg_gain = np.mean(gains[:window])
        avg_loss = np.mean(losses[:window])
        for i in range(window, len(gains)):
            avg_gain = (avg_gain * (window - 1) + gains[i]) / window
            avg_loss = (avg_loss * (window - 1) + losses[i]) / window
        if avg_loss == 0:
            rsi = 100.0
        else:
            rs = avg_gain / avg_loss
            rsi = 100.0 - (100.0 / (1.0 + rs))
    else:
        rsi = 50.0

    result["rsi_14"] = round(rsi, 2)
    result["alpha_factors"]["momentum"] = int(round(rsi))

    # ── 2) Valuation Score: price position within 52-week range ──
    high_52 = info.get("fiftyTwoWeekHigh")
    low_52 = info.get("fiftyTwoWeekLow")
    price = info.get("currentPrice") or info.get("regularMarketPrice")

    if high_52 and low_52 and price and high_52 != low_52:
        # Score 0-100: 100 = at 52-wk low (cheapest), 0 = at 52-wk high (most expensive)
        position = (price - low_52) / (high_52 - low_52)
        valuation_score = int(round((1.0 - position) * 100))
        valuation_score = max(0, min(100, valuation_score))
    else:
        valuation_score = 50

    # Adjust with P/E if available (lower P/E = higher valuation score)
    trailing_pe = info.get("trailingPE")
    if trailing_pe and isinstance(trailing_pe, (int, float)) and trailing_pe > 0:
        # Sector-agnostic: P/E < 15 is "cheap", > 40 is "expensive"
        pe_score = max(0, min(100, int(100 - (trailing_pe - 10) * 1.5)))
        valuation_score = int(round(valuation_score * 0.6 + pe_score * 0.4))
        valuation_score = max(0, min(100, valuation_score))

    result["alpha_factors"]["valuation"] = valuation_score

    # ── 3) Sentiment Score: analyst consensus + earnings proximity ──
    rec = info.get("recommendationKey", "").lower()
    rec_map = {"strong_buy": 90, "buy": 75, "overweight": 68,
               "hold": 50, "underweight": 35, "sell": 25, "strong_sell": 10}
    sentiment_base = rec_map.get(rec, 50)

    # Boost/penalize by number of analyst ratings
    num_analysts = info.get("numberOfAnalystOpinions", 0)
    if num_analysts and num_analysts > 20:
        sentiment_base = min(100, sentiment_base + 5)

    result["alpha_factors"]["sentiment"] = max(0, min(100, sentiment_base))

    # ── 4) Volatility & Drift-Based Projections ──
    daily_returns = np.diff(closes) / closes[:-1]
    mu = float(np.mean(daily_returns))         # average daily return (drift)
    sigma = float(np.std(daily_returns))        # daily volatility

    result["volatility_30d"] = round(sigma * 100, 4)
    result["annualized_vol"] = round(sigma * np.sqrt(252) * 100, 2)

    # Geometric Brownian Motion expected value: E[S_t] = S_0 * exp((mu - 0.5*sigma^2) * t)
    # Simplified to percentage change: exp((mu - 0.5*sigma^2)*t) - 1
    drift = mu - 0.5 * sigma**2
    proj_1d = (np.exp(drift * 1) - 1) * 100
    proj_1w = (np.exp(drift * 5) - 1) * 100
    proj_1y = (np.exp(drift * 252) - 1) * 100

    def fmt_proj(val):
        return f"+{val:.1f}%" if val >= 0 else f"{val:.1f}%"

    result["projections"]["one_day"] = fmt_proj(proj_1d)
    result["projections"]["one_week"] = fmt_proj(proj_1w)
    result["projections"]["one_year"] = fmt_proj(proj_1y)

    print(f"   📊 Technicals: RSI={rsi:.1f} Val={valuation_score} "
          f"Sent={sentiment_base} σ={sigma:.4f} μ={mu:.4f}")
    print(f"   📈 Projections: 1D={result['projections']['one_day']} "
          f"1W={result['projections']['one_week']} 1Y={result['projections']['one_year']}")

    return result


def prepare_stocks_context(ticker: str) -> dict:
    """Fetch live stock data + compute real technicals. Returns context dict or error dict."""
    print(f"\n📈 Fetching live data for ticker: {ticker.upper()} ...")

    if ticker.upper() == "UNKNOWN":
        return {"error": True,
                "summary": "Could not identify a stock ticker from your query. "
                           "Try including a ticker symbol (e.g. AAPL, TSLA, NVDA) "
                           "or a company name."}
    try:
        stock = yf.Ticker(ticker)
        info = stock.info
        name = info.get("longName", ticker)
        price = info.get("currentPrice") or info.get("regularMarketPrice")
        mc = info.get("marketCap")
        mc_str = (f"${mc/1e12:.2f}T" if mc and mc > 1e12
                  else f"${mc/1e9:.1f}B" if mc else "N/A")
        earn_ts = info.get("earningsTimestamp")
        earn_str = (datetime.fromtimestamp(earn_ts, tz=timezone.utc).strftime("%B %d, %Y")
                    if earn_ts else "Not available")

        data_summary = "\n".join([
            f"Stock: {name} ({ticker.upper()})",
            f"Sector: {info.get('sector', 'N/A')}",
            f"Current Price: ${price}",
            f"Previous Close: ${info.get('previousClose')}",
            f"52-Week High/Low: ${info.get('fiftyTwoWeekHigh')} / ${info.get('fiftyTwoWeekLow')}",
            f"Trailing P/E: {info.get('trailingPE')} | Forward P/E: {info.get('forwardPE')}",
            f"Market Cap: {mc_str}",
            f"Analyst Consensus: {info.get('recommendationKey', 'N/A')}",
            f"Next Earnings: {earn_str}",
        ])

        hist = stock.history(period="1mo")
        price_history = [
            {"Date": idx.strftime("%Y-%m-%d"), "Close": round(row["Close"], 2), "Volume": int(row["Volume"])}
            for idx, row in hist.iterrows()
        ] if not hist.empty else []

        vol_summary = ""
        if not hist.empty and len(hist) > 2:
            closes = hist["Close"].values
            daily_returns = np.diff(closes) / closes[:-1]
            daily_vol = float(np.std(daily_returns))
            pct_30d = float((closes[-1] - closes[0]) / closes[0])
            vol_summary = (f"\nVolatility Context:\n"
                           f"  Daily Return Std: {daily_vol:.4f} ({daily_vol*100:.2f}%)\n"
                           f"  30-Day Change: {pct_30d:+.2%}\n"
                           f"  Annualized Volatility: {daily_vol * (252**0.5):.2%}")

        # ── Compute REAL technical indicators ──
        technicals = compute_technicals(stock, info)

        return {"name": name, "ticker": ticker.upper(), "data_summary": data_summary,
                "vol_summary": vol_summary, "price_history": price_history,
                "technicals": technicals}

    except Exception as e:
        return {"error": True,
                "summary": f"Could not fetch data for '{ticker.upper()}'. "
                           f"This ticker may not exist. Detail: {e}"}


def run_stocks_judge(ctx: dict, original_query: str,
                     bull_args: list = None, bear_args: list = None) -> dict:
    """Run the LLM judge for verdict/confidence/summary only.
    Alpha factors and projections come from compute_technicals() — not the LLM."""
    ticker = ctx["ticker"]
    technicals = ctx.get("technicals", {})
    bull_args = bull_args or []
    bear_args = bear_args or []

    debate_section = ""
    if bull_args and bear_args:
        bull_full = " | ".join(bull_args)
        bear_full = " | ".join(bear_args)
        debate_section = (f"\nDebate Transcript:\n"
                          f"The Bull argues: \"{bull_full}\"\n"
                          f"The Bear argues: \"{bear_full}\"\n"
                          f"Weigh both sides before ruling.\n")

    # Pre-computed quant context for the judge to reference
    tech_ctx = (f"\nQuantitative Indicators (pre-computed):\n"
                f"  RSI-14: {technicals.get('rsi_14', 'N/A')}\n"
                f"  Valuation Score: {technicals.get('alpha_factors', {}).get('valuation', 'N/A')}/100\n"
                f"  Analyst Sentiment: {technicals.get('alpha_factors', {}).get('sentiment', 'N/A')}/100\n"
                f"  30-Day Volatility: {technicals.get('volatility_30d', 'N/A')}%\n"
                f"  GBM 1-Day Projection: {technicals.get('projections', {}).get('one_day', 'N/A')}\n")

    prompt = f"""You are a Quantitative Equities Analyst and final arbiter. A client asked: "{original_query}"
Live data for {ticker}:
{ctx['data_summary']}
{ctx['vol_summary']}
{tech_ctx}
{debate_section}
Respond with ONLY a JSON object, no other text:
{{"verdict": "BUY", "confidence": "85%", "summary": "Exactly 2 sentences. Thesis then key risk."}}
Rules:
- verdict: 1-3 words ALL CAPS (e.g. BUY, SELL, STRONG BUY, HOLD, AVOID).
- confidence: ends with %.
- summary: exactly 2 sentences, professional, data-driven. Reference the RSI and key metrics.
- No text outside JSON. Do NOT include projections or alpha_factors — those are computed externally."""

    raw = generate(prompt, max_tokens=250, temperature=0.2)
    try:
        parsed = _parse_llm_json(raw)
    except Exception:
        parsed = {"verdict": "REVIEW", "confidence": "50%", "summary": raw[:300]}

    log_prediction(domain="stocks", target=ticker,
                   llm_verdict=parsed.get("verdict", "N/A"),
                   confidence=parsed.get("confidence"),
                   summary=parsed.get("summary"))

    # ── Merge: LLM judgment + deterministic quant data ──
    alpha = technicals.get("alpha_factors", {"valuation": 50, "momentum": 50, "sentiment": 50})
    proj = technicals.get("projections", {"one_day": "N/A", "one_week": "N/A", "one_year": "N/A"})

    return {
        "verdict": parsed.get("verdict", "N/A"),
        "confidence": parsed.get("confidence", "N/A"),
        "summary": parsed.get("summary", "Analysis unavailable."),
        "raw_data": ctx["price_history"], "ticker": ticker, "name": ctx["name"],
        "projections": proj,
        "alpha_factors": alpha,
    }


def stocks_agent(ticker: str, original_query: str) -> dict:
    """Legacy wrapper — fetches data + runs judge in one call."""
    ctx = prepare_stocks_context(ticker)
    if ctx.get("error"):
        return ctx
    return run_stocks_judge(ctx, original_query)


# ─── NBA SPORTS AGENT ───
def _resolve_nba_team(subject: str) -> Optional[dict]:
    """Fuzzy-match a name to nba_api team list."""
    all_teams = nba_teams_static.get_teams()
    s = subject.lower()
    for t in all_teams:
        if s in (t["nickname"].lower(), t["city"].lower(),
                 t["full_name"].lower(), t["abbreviation"].lower()):
            return t
    for t in all_teams:
        if s in t["full_name"].lower() or t["nickname"].lower() in s:
            return t
    return None


def prepare_nba_context(subject: str) -> dict:
    """Fetch all NBA data for a team. Returns context dict or error dict. No LLM calls."""
    print(f"\n🏀 Looking up NBA team: '{subject}' ...")
    team = _resolve_nba_team(subject)
    if not team:
        return {"error": True, "summary": f"Could not find an NBA team matching '{subject}'."}

    team_id, team_name, team_abbr = team["id"], team["full_name"], team["abbreviation"]

    time.sleep(0.5)
    try:
        board = scoreboardv2.ScoreboardV2(game_date=date.today().strftime("%Y-%m-%d"), league_id='00')
        gh, ls, so = (board.game_header.get_data_frame(),
                      board.line_score.get_data_frame(),
                      board.series_standings.get_data_frame())
    except Exception as e:
        return {"error": True, "summary": f"Could not fetch scoreboard: {e}"}

    todays_game_info = "No game scheduled today."
    rows = gh[(gh["HOME_TEAM_ID"] == team_id) | (gh["VISITOR_TEAM_ID"] == team_id)]
    if not rows.empty:
        r = rows.iloc[0]
        h_abbr = ls.loc[ls["TEAM_ID"] == r["HOME_TEAM_ID"], "TEAM_ABBREVIATION"].values
        v_abbr = ls.loc[ls["TEAM_ID"] == r["VISITOR_TEAM_ID"], "TEAM_ABBREVIATION"].values
        matchup = f"{v_abbr[0] if len(v_abbr) else '?'} @ {h_abbr[0] if len(h_abbr) else '?'}"
        sr = so[so["GAME_ID"] == r["GAME_ID"]]
        series = (f"Series: {sr.iloc[0].get('HOME_TEAM_WINS','?')}-{sr.iloc[0].get('VISITOR_TEAM_WINS','?')}"
                  if not sr.empty else "Series record unavailable")
        todays_game_info = f"{matchup} | Tip-off: {r['GAME_STATUS_TEXT']} | {series}"

    time.sleep(0.5)
    game_log_data, season_label = [], "N/A"

    # Compute current NBA season dynamically (season starts in October)
    today = date.today()
    if today.month >= 10:
        season_str = f"{today.year}-{str(today.year + 1)[2:]}"
    else:
        season_str = f"{today.year - 1}-{str(today.year)[2:]}"

    try:
        log = teamgamelog.TeamGameLog(team_id=team_id, season=season_str, season_type_all_star='Playoffs')
        df = log.get_data_frames()[0]
        if df.empty:
            log = teamgamelog.TeamGameLog(team_id=team_id, season=season_str, season_type_all_star='Regular Season')
            df = log.get_data_frames()[0]
            season_label = "Regular Season"
        else:
            season_label = "Playoffs"
        for _, g in df[(df["WL"].isin(["W", "L"])) & (df["PTS"] > 0)].head(5).iterrows():
            pts, pm = int(g.get("PTS", 0)), int(g.get("PLUS_MINUS", 0))
            opp = pts - pm
            game_log_data.append({
                "Date": g.get("GAME_DATE", ""), "Matchup": g.get("MATCHUP", ""),
                "W/L": g.get("WL", "?"), "Team_PTS": pts, "Opp_PTS": opp,
                "Total_PTS": pts + opp, "AST": int(g.get("AST", 0)),
                "REB": int(g.get("REB", 0)),
                "FG%": f"{g.get('FG_PCT', 0):.1%}" if g.get('FG_PCT') else "N/A",
            })
    except Exception as e:
        print(f"   ⚠️ Could not fetch game log: {e}")

    time.sleep(0.5)
    standing_str = "Standing unavailable."
    try:
        east = board.east_conf_standings_by_day.get_data_frame()
        west = board.west_conf_standings_by_day.get_data_frame()
        is_west = team_id in west["TEAM_ID"].values
        conf_df = west if is_west else east
        conf_name = "West" if is_west else "East"
        # Sort by W_PCT descending to get actual rank from position
        if "W_PCT" in conf_df.columns:
            conf_df = conf_df.sort_values("W_PCT", ascending=False).reset_index(drop=True)
        ts = conf_df[conf_df["TEAM_ID"] == team_id]
        if not ts.empty:
            rank = ts.index[0] + 1  # 0-indexed → 1-indexed rank
            s = ts.iloc[0]
            standing_str = (f"{conf_name} — #{rank} | "
                            f"{s.get('W','?')}-{s.get('L','?')} "
                            f"({s.get('HOME_RECORD','?')} H, {s.get('ROAD_RECORD','?')} A) | "
                            f"Win%: {s.get('W_PCT','?')}")
    except Exception as e:
        print(f"   ⚠️ Could not fetch standings: {e}")

    recent_lines = "\n".join(
        f"  {g['Date']} | {g['Matchup']} | {g['W/L']} | Team:{g['Team_PTS']} Opp:{g['Opp_PTS']} Total:{g['Total_PTS']}"
        for g in game_log_data
    ) or "No recent games."
    data_summary = (f"Team: {team_name} ({team_abbr})\nSeason: {season_label}\n"
                    f"Today: {todays_game_info}\nStanding: {standing_str}\n"
                    f"Last 5 Games:\n{recent_lines}")

    if game_log_data:
        avg_pts = sum(g["Team_PTS"] for g in game_log_data) / len(game_log_data)
        avg_opp = sum(g["Opp_PTS"] for g in game_log_data) / len(game_log_data)
        wins_count = sum(1 for g in game_log_data if g["W/L"] == "W")
        wpct = wins_count / len(game_log_data)
    else:
        avg_pts, avg_opp, wpct = 105.0, 105.0, 0.50

    # In NBA matchup notation, "LAL vs. BOS" = LAL at home, "LAL @ BOS" = LAL away
    # If team_abbr appears before "vs." it's home; if after "@" it's away
    is_home = 0
    if not rows.empty:
        home_id = rows.iloc[0]["HOME_TEAM_ID"]
        is_home = 1 if home_id == team_id else 0
    team_stats = {"avg_pts": avg_pts, "win_pct": wpct, "home": is_home}
    # Note: opponent win_pct from last 5 games is a rough proxy;
    # a proper implementation would look up the actual opponent's season record
    opponent_stats = {"avg_pts": avg_opp, "win_pct": max(0.0, min(1.0, 1.0 - wpct))}
    win_prob = calculate_win_probability(team_stats, opponent_stats)

    return {
        "team_name": team_name, "team_abbr": team_abbr, "data_summary": data_summary,
        "game_log_data": game_log_data, "todays_game": todays_game_info,
        "standing": standing_str, "win_probability": win_prob,
    }


def run_nba_judge(ctx: dict, original_query: str, bull_args: list, bear_args: list) -> dict:
    """Run the NBA Judge on debate transcript. Returns parsed result."""
    team_name = ctx["team_name"]
    win_prob = ctx["win_probability"]
    win_pct_str = f"{win_prob:.0%}"
    bull_full = " | ".join(bull_args)
    bear_full = " | ".join(bear_args)

    judge_prompt = f"""You are The Judge — a neutral, data-driven NBA arbiter.
A user asked: "{original_query}"
Team: {team_name}
The Quant Engine computed a win probability of {win_prob:.2%} for {team_name}.
The Bull argues: "{bull_full}"
The Bear argues: "{bear_full}"

Weigh both the quantitative probability AND the qualitative debate arguments.
Form your own independent verdict.

Respond with ONLY a JSON object:
{{{{"verdict": "YES" or "NO", "confidence": "55%", "summary": "Exactly 3 sentences.", "alpha_factors": {{"offense": 0, "defense": 0, "matchup": 0}}}}}}
Rules:
- verdict: your honest assessment — YES if you believe {team_name} wins, NO otherwise.
- confidence: your confidence as a percentage (0-100%). Consider the quant probability ({win_prob:.0%}) as a starting point but adjust based on the debate.
- alpha_factors: 0-100 scores. offense = scoring ability, defense = defensive strength, matchup = how favorable the matchup is.
- No text outside JSON."""

    judge_raw = call_debate_agent(judge_prompt, "⚖️  Judge", max_tokens=350)
    try:
        parsed = _parse_llm_json(judge_raw)
    except Exception:
        parsed = {"verdict": "YES" if win_prob > 0.50 else "NO",
                  "confidence": win_pct_str, "summary": judge_raw[:300]}

    # Use the LLM's verdict — only fall back to quant if parsing failed
    final_verdict = parsed.get("verdict", "YES" if win_prob > 0.50 else "NO").upper().strip()
    if final_verdict not in ("YES", "NO"):
        final_verdict = "YES" if win_prob > 0.50 else "NO"

    alpha = parsed.get("alpha_factors", {})
    if not isinstance(alpha, dict):
        alpha = {}

    log_prediction(domain="sports", target=team_name, llm_verdict=final_verdict,
                   confidence=parsed.get("confidence", win_pct_str),
                   summary=parsed.get("summary"), quant_probability=win_prob)

    return {
        "verdict": final_verdict,
        "confidence": parsed.get("confidence", win_pct_str),
        "summary": parsed.get("summary", "Analysis unavailable."),
        "raw_data": ctx["game_log_data"], "team_name": team_name,
        "todays_game": ctx["todays_game"], "standing": ctx["standing"],
        "win_probability": win_prob,
        "alpha_factors": {
            "offense": int(alpha.get("offense", 50)),
            "defense": int(alpha.get("defense", 50)),
            "matchup": int(alpha.get("matchup", 50)),
        },
    }


# ─── CLI DISPATCHER ───
if __name__ == "__main__":
    q = "Should I buy Nvidia before earnings?"
    print(f"\n📥 Query: '{q}'")
    route = route_query(q)
    print(f"🧭 Route: {json.dumps(route, indent=2)}")
    if route["domain"] == "stocks":
        ctx = prepare_stocks_context(resolve_ticker(route["subject"]))
        if not ctx.get("error"):
            r = run_stocks_judge(ctx, q)
            print(f"💡 {r['verdict']} | {r['confidence']}\n   {r['summary']}")
