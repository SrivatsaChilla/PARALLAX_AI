"""Query routing (keyword classification) + ticker resolution."""
import re

import yfinance as yf

import config  # noqa: F401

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
        try:
            probe = yf.Ticker(subject)
            hist = probe.history(period="5d")
            if not hist.empty:
                return subject
            print(f"   ⚠️ '{subject}' did not return recent price history.")
        except Exception as e:
            print(f"   ⚠️ Direct ticker validation failed for {subject}: {e}")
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


