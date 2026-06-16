"""Backward-compatible facade.

The implementation was split into focused modules (config, llm, db, news,
quant, stocks, nba, routing). This module re-exports the public + internal
names that app.py, grader-adjacent code, and the test suite import as
`first_agent.<name>`, so nothing downstream had to change.
"""
import config  # noqa: F401  (bootstrap: load_dotenv + safe print)

from llm import (  # noqa: F401
    GROQ_MODEL, GEMINI_MODEL, GEMINI_DEBATE_MODEL,
    gemini_client, groq_client,
    _response_cache, _RESPONSE_CACHE_MAX, _cache_get, _cache_put,
    _call_groq, _call_gemini, generate, _parse_llm_json,
    _is_judge_label, _complete_sentences, _prepare_debate_prompt, call_debate_agent,
)
from db import supabase_client, log_prediction  # noqa: F401
from news import (  # noqa: F401
    CATALYST_KEYWORDS, POSITIVE_NEWS_KW, NEGATIVE_NEWS_KW,
    _ssl_context, _rss_news_search, _tokenize_relevance, _relevant_to_terms,
    _normalize_yfinance_news, _score_catalyst_risk, _keyword_sentiment,
    score_news_sentiment, format_news_context, fetch_stock_catalysts,
    fetch_sports_catalysts, _regime_score, _regime_label, _pct_change,
    fetch_market_regime,
)
from quant import (  # noqa: F401
    _clamp, _fmt_pct, _parse_projection,
    NEWS_W, REGIME_W, EXTERNAL_CAP, CONVICTION_CEILING, CONVICTION_FLOOR,
    compute_stock_signal, compute_conviction,
)
from stocks import (  # noqa: F401
    compute_technicals, prepare_stocks_context, run_stocks_judge, stocks_agent,
)
from nba import (  # noqa: F401
    WIN_PROB_COEF, calculate_win_probability, nba_confidence, nba_data_quality,
    _resolve_nba_team, _nba_season_for_today, _team_by_id, _extract_game_info,
    _find_next_nba_game, _recent_team_stats, prepare_nba_context, run_nba_judge,
)
from routing import (  # noqa: F401
    NBA_NICKNAMES, NBA_EXTRA, COMPANY_TO_TICKER, STOCKS_KEYWORDS,
    route_query, resolve_ticker,
)


if __name__ == "__main__":
    import json
    q = "Should I buy Nvidia before earnings?"
    print(f"\n📥 Query: '{q}'")
    route = route_query(q)
    print(f"🧭 Route: {json.dumps(route, indent=2)}")
    if route["domain"] == "stocks":
        ctx = prepare_stocks_context(resolve_ticker(route["subject"]))
        if not ctx.get("error"):
            r = run_stocks_judge(ctx, q)
            print(f"💡 {r['verdict']} | {r['confidence']}\n   {r['summary']}")
