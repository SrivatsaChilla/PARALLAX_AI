"""News + catalysts (RSS / yfinance), directional sentiment, market regime."""
import re
import ssl
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone

import yfinance as yf

import config  # noqa: F401
from llm import generate, _parse_llm_json

CATALYST_KEYWORDS = {
    "war", "attack", "sanction", "tariff", "export control", "election",
    "regulation", "lawsuit", "antitrust", "investigation", "recall",
    "strike", "shutdown", "fed", "rate cut", "rate hike", "inflation",
    "guidance", "earnings", "downgrade", "upgrade", "bankruptcy",
    "merger", "acquisition", "injury", "suspension", "trade", "rest",
}


def _ssl_context():
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


def _rss_news_search(query: str, limit: int = 5) -> list[dict]:
    """Fetch recent Google News RSS items with no third-party dependency."""
    encoded = urllib.parse.quote_plus(query)
    url = f"https://news.google.com/rss/search?q={encoded}&hl=en-US&gl=US&ceid=US:en"
    req = urllib.request.Request(url, headers={"User-Agent": "PARALLAX/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=4, context=_ssl_context()) as resp:
            xml = resp.read()
        root = ET.fromstring(xml)
    except Exception as e:
        print(f"   ⚠️ News RSS failed for '{query}': {e}")
        return []

    items = []
    for item in root.findall("./channel/item")[:limit]:
        title = (item.findtext("title") or "").strip()
        link = (item.findtext("link") or "").strip()
        published = (item.findtext("pubDate") or "").strip()
        if title:
            items.append({"title": title, "url": link, "published": published, "source": "Google News"})
    return items


def _tokenize_relevance(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]{3,}", text.lower()) if t not in {
        "inc", "corp", "corporation", "company", "class", "stock", "stocks",
        "share", "shares", "today", "news", "the", "and", "for", "with",
    }}


def _relevant_to_terms(item: dict, terms: set[str], allow_macro: bool = False) -> bool:
    title = item.get("title", "").lower()
    if terms and any(term in title for term in terms):
        return True
    if allow_macro and any(kw in title for kw in CATALYST_KEYWORDS):
        return True
    return False


def _normalize_yfinance_news(raw_items: list, limit: int = 5) -> list[dict]:
    items = []
    for item in (raw_items or [])[:limit]:
        content = item.get("content", item) if isinstance(item, dict) else {}
        title = content.get("title") or item.get("title") if isinstance(item, dict) else ""
        url = (content.get("canonicalUrl") or {}).get("url") if isinstance(content.get("canonicalUrl"), dict) else content.get("clickThroughUrl")
        if isinstance(url, dict):
            url = url.get("url")
        provider = content.get("provider", {}) if isinstance(content.get("provider"), dict) else {}
        published = content.get("pubDate") or content.get("displayTime") or item.get("providerPublishTime", "")
        if isinstance(published, (int, float)):
            published = datetime.fromtimestamp(published, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        if title:
            items.append({
                "title": str(title),
                "url": url or "",
                "published": str(published),
                "source": provider.get("displayName") or item.get("publisher", "Yahoo Finance"),
            })
    return items


def _score_catalyst_risk(items: list[dict]) -> int:
    score = 0
    for item in items:
        title = item.get("title", "").lower()
        hits = sum(1 for kw in CATALYST_KEYWORDS if kw in title)
        score += min(20, hits * 10)
    return max(0, min(100, score))


# ─── DIRECTIONAL NEWS SENTIMENT ───
POSITIVE_NEWS_KW = {
    "upgrade", "upgraded", "beats", "beat", "record", "surge", "surges", "soar",
    "soars", "rally", "rallies", "approval", "approved", "partnership", "buyback",
    "raised", "raises", "outperform", "strong", "growth", "wins", "win", "boost",
    "jumps", "gains", "expansion", "launch", "breakthrough", "tops",
}
NEGATIVE_NEWS_KW = {
    "lawsuit", "probe", "investigation", "downgrade", "downgraded", "recall",
    "miss", "misses", "missed", "layoffs", "layoff", "sanction", "sanctions",
    "war", "ban", "banned", "halt", "halted", "plunge", "plunges", "slump",
    "fraud", "bankruptcy", "warning", "cuts", "cut", "weak", "decline", "falls",
    "drop", "drops", "scandal", "delay", "delayed",
}


def _keyword_sentiment(items: list[dict]) -> int:
    """Crude directional sentiment from headline keywords. −100 (bearish) .. +100 (bullish)."""
    pos = neg = 0
    for item in items:
        title = item.get("title", "").lower()
        pos += sum(1 for kw in POSITIVE_NEWS_KW if kw in title)
        neg += sum(1 for kw in NEGATIVE_NEWS_KW if kw in title)
    total = pos + neg
    if total == 0:
        return 0
    return int(round((pos - neg) / total * 100))


def score_news_sentiment(items: list[dict], subject: str = "") -> dict:
    """Rate whether the headline flow is net bullish or bearish for `subject`.

    Uses one fast Groq call; falls back to keyword tally on any failure.
    Returns {sentiment: -100..100, confidence: 0..100, rationale, source}.
    """
    if not items:
        return {"sentiment": 0, "confidence": 0,
                "rationale": "No recent headlines.", "source": "none"}

    headlines = "\n".join(f"- {i.get('title','')}" for i in items[:10])
    prompt = (
        f"You are a markets news analyst. Based ONLY on these recent headlines about "
        f"{subject or 'the company'}, rate the net sentiment for the stock.\n\n"
        f"{headlines}\n\n"
        f'Respond with ONLY JSON: {{"sentiment": <int -100 to 100>, '
        f'"confidence": <int 0 to 100>, "rationale": "<one short sentence>"}}\n'
        f"sentiment: negative = bearish, positive = bullish, 0 = neutral/mixed."
    )
    try:
        raw = generate(prompt, max_tokens=120, temperature=0.2)
        parsed = _parse_llm_json(raw)
        sentiment = int(max(-100, min(100, float(parsed.get("sentiment", 0)))))
        confidence = int(max(0, min(100, float(parsed.get("confidence", 50)))))
        rationale = str(parsed.get("rationale", "")).strip()[:200] or "No rationale provided."
        return {"sentiment": sentiment, "confidence": confidence,
                "rationale": rationale, "source": "llm"}
    except Exception as e:
        print(f"   ⚠️ News sentiment LLM failed ({e}); using keyword fallback.")
        s = _keyword_sentiment(items)
        return {"sentiment": s, "confidence": 40 if s else 20,
                "rationale": "Keyword-based estimate (LLM unavailable).",
                "source": "keyword"}


def format_news_context(items: list[dict], risk_score: int, note: str = "") -> str:
    """Format catalysts for prompts."""
    lines = [f"Catalyst Risk Score: {risk_score}/100"]
    if note:
        lines.append(f"Coverage Note: {note}")
    if not items:
        lines.append("No recent catalyst headlines were retrieved.")
        return "\n".join(lines)
    lines.append("Recent Catalyst Headlines:")
    for i, item in enumerate(items[:8], 1):
        pub = f" ({item.get('published')})" if item.get("published") else ""
        src = f" — {item.get('source')}" if item.get("source") else ""
        lines.append(f"  {i}. {item.get('title')}{src}{pub}")
    return "\n".join(lines)


def fetch_stock_catalysts(stock, ticker: str, company_name: str, sector: str = "") -> dict:
    """Collect company, sector, macro, and geopolitical headlines for stock analysis."""
    company_terms = _tokenize_relevance(f"{company_name} {ticker}")
    items = []
    try:
        yf_items = _normalize_yfinance_news(getattr(stock, "news", []), limit=12)
        items.extend(i for i in yf_items if _relevant_to_terms(i, company_terms))
    except Exception as e:
        print(f"   ⚠️ yfinance news failed for {ticker}: {e}")

    rss_queries = [
        (f'"{company_name}" {ticker} stock earnings guidance lawsuit regulation', False),
        (f'{ticker} stock news today', False),
        (f'{sector} stocks Fed inflation tariffs sanctions war regulation' if sector else
         'stocks Fed inflation tariffs sanctions war regulation', True),
    ]
    seen = {i.get("title", "").lower() for i in items}
    for query, allow_macro in rss_queries:
        for item in _rss_news_search(query, limit=4):
            key = item.get("title", "").lower()
            if key and key not in seen and _relevant_to_terms(item, company_terms, allow_macro=allow_macro):
                seen.add(key)
                items.append(item)

    risk_score = _score_catalyst_risk(items)
    sentiment = score_news_sentiment(items[:10], company_name or ticker)
    return {
        "items": items[:10],
        "risk_score": risk_score,
        "sentiment": sentiment["sentiment"],
        "sentiment_confidence": sentiment["confidence"],
        "sentiment_rationale": sentiment["rationale"],
        "sentiment_source": sentiment["source"],
        "summary": format_news_context(
            items[:10], risk_score,
            "Company headlines plus macro/geopolitical RSS queries. Treat as catalyst context, not confirmed causality."
        ),
    }


def fetch_sports_catalysts(team_name: str, opponent_name: str = "") -> dict:
    """Collect injury/rotation/schedule headlines for NBA analysis."""
    query = f'"{team_name}" NBA injuries lineup suspension trade'
    if opponent_name:
        query += f' "{opponent_name}"'
    items = _rss_news_search(query, limit=8)
    risk_score = _score_catalyst_risk(items)
    return {
        "items": items[:8],
        "risk_score": risk_score,
        "summary": format_news_context(
            items[:8], risk_score,
            "NBA news RSS focused on injuries, lineup changes, suspensions, and trades."
        ),
    }


# ─── MARKET REGIME (macro / geopolitical backdrop) ───
def _regime_score(vix: float, oil_5d: float, spx_20d: float) -> int:
    """0-100 risk gauge. Higher = more risk-off (fear high, oil shocked, market falling)."""
    score = 50.0
    # VIX: ~13 calm, 20 elevated, 28+ high fear.
    if vix:
        score += (vix - 18.0) * 1.6
    # Oil shock in either direction signals geopolitical stress (e.g. Iran war).
    score += min(18.0, abs(oil_5d) * 1.2)
    # Falling S&P adds risk; rising market relieves it.
    score -= spx_20d * 1.5
    return int(round(max(0, min(100, score))))


def _regime_label(score: int) -> str:
    return "RISK-ON" if score < 40 else "RISK-OFF" if score > 60 else "NEUTRAL"


def _pct_change(series, lookback: int) -> float:
    """Percent change over the last `lookback` bars of a price series."""
    vals = [float(v) for v in series if v == v]  # drop NaNs
    if len(vals) < 2:
        return 0.0
    ref = vals[-min(lookback + 1, len(vals))]
    return (vals[-1] - ref) / ref * 100.0 if ref else 0.0


def fetch_market_regime() -> dict:
    """Snapshot the macro backdrop: VIX (fear), oil 5-day move (geopolitical
    proxy), S&P 500 20-day trend. Returns a risk-on/off read shared across all
    tickers. Meant to be cached at the app layer."""
    vix = oil_5d = spx_20d = 0.0
    try:
        data = yf.download(["^VIX", "CL=F", "^GSPC"], period="2mo",
                           progress=False, auto_adjust=True)["Close"]
        vix = float(data["^VIX"].dropna().iloc[-1])
        oil_5d = _pct_change(data["CL=F"].dropna().tolist(), 5)
        spx_20d = _pct_change(data["^GSPC"].dropna().tolist(), 20)
    except Exception as e:
        print(f"   ⚠️ Market regime fetch failed: {e}")
        return {"vix": 0, "oil_5d": 0, "spx_20d": 0, "regime_score": 50,
                "label": "NEUTRAL", "flags": [], "available": False,
                "summary": "Market regime data unavailable."}

    score = _regime_score(vix, oil_5d, spx_20d)
    label = _regime_label(score)
    flags = []
    if vix >= 28:
        flags.append(f"VIX {vix:.0f} — high fear")
    elif vix >= 20:
        flags.append(f"VIX {vix:.0f} — elevated")
    if abs(oil_5d) >= 6:
        flags.append(f"Oil {oil_5d:+.0f}% (5d) — geopolitical stress")
    if spx_20d <= -3:
        flags.append(f"S&P 20d {spx_20d:+.0f}% — downtrend")
    elif spx_20d >= 3:
        flags.append(f"S&P 20d {spx_20d:+.0f}% — uptrend")

    summary = (f"Market Regime: {label} ({score}/100 risk-off). "
               f"VIX {vix:.1f}, Oil 5d {oil_5d:+.1f}%, S&P 20d {spx_20d:+.1f}%."
               + (" " + "; ".join(flags) if flags else ""))
    return {"vix": round(vix, 1), "oil_5d": round(oil_5d, 1),
            "spx_20d": round(spx_20d, 1), "regime_score": score,
            "label": label, "flags": flags, "available": True, "summary": summary}

