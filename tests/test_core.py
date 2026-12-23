"""Unit tests for PARALLAX's pure logic — no network, no LLM, no DB.

Dummy API env vars are set before import so the modules' module-level client
construction succeeds in CI without real secrets.
"""
import os

os.environ.setdefault("GEMINI_API_KEY", "test-key")
os.environ.setdefault("SUPABASE_URL", "https://test.supabase.co")
os.environ.setdefault("SUPABASE_KEY", "test-key")

import first_agent as fa
import grader


# ─── win probability (closed-form heuristic) ───
def test_winprob_even_matchup_with_home_edge():
    p = fa.calculate_win_probability(
        {"avg_pts": 110, "win_pct": 0.5, "home": 1},
        {"avg_pts": 110, "win_pct": 0.5})
    assert 0.5 < p < 0.65  # home edge tilts an otherwise even game

def test_winprob_better_team_favored():
    strong = fa.calculate_win_probability(
        {"avg_pts": 118, "win_pct": 0.7, "home": 1},
        {"avg_pts": 104, "win_pct": 0.35})
    weak = fa.calculate_win_probability(
        {"avg_pts": 104, "win_pct": 0.35, "home": 0},
        {"avg_pts": 118, "win_pct": 0.7})
    assert strong > 0.7
    assert weak < 0.3

def test_winprob_clamped_and_symmetric_defaults():
    # Extreme inputs never produce certainty.
    p = fa.calculate_win_probability(
        {"avg_pts": 200, "win_pct": 1.0, "home": 1},
        {"avg_pts": 50, "win_pct": 0.0})
    assert 0.05 <= p <= 0.95
    # Identical teams, no home flag → coin flip.
    even = fa.calculate_win_probability({"avg_pts": 110, "win_pct": 0.5},
                                        {"avg_pts": 110, "win_pct": 0.5})
    assert even == 0.5


# ─── stock signal ───
def test_signal_appends_ticker():
    sig = fa.compute_stock_signal(
        {"alpha_factors": {"momentum": 80, "valuation": 70, "sentiment": 85},
         "projections": {"one_week": "+2.0%", "one_month": "+5.0%"},
         "annualized_vol": 20}, {}, ticker="NVDA")
    assert sig["model_verdict"].endswith("NVDA")
    assert 0 <= sig["signal_score"] <= 100

def test_signal_bearish_inputs_lower_score():
    bear = fa.compute_stock_signal(
        {"alpha_factors": {"momentum": 20, "valuation": 15, "sentiment": 20},
         "projections": {"one_week": "-3.0%", "one_month": "-8.0%"},
         "annualized_vol": 70}, {"risk_score": 80}, ticker="XYZ")
    bull = fa.compute_stock_signal(
        {"alpha_factors": {"momentum": 85, "valuation": 80, "sentiment": 90},
         "projections": {"one_week": "+3.0%", "one_month": "+9.0%"},
         "annualized_vol": 18}, {"risk_score": 0}, ticker="XYZ")
    assert bear["signal_score"] < bull["signal_score"]


# ─── JSON extraction ───
def test_parse_json_fenced():
    assert fa._parse_llm_json('```json\n{"verdict": "BUY NVDA"}\n```')["verdict"] == "BUY NVDA"

def test_parse_json_bare_and_nested():
    assert fa._parse_llm_json('noise {"a": 1} trailing')["a"] == 1
    assert fa._parse_llm_json('{"x": {"y": 2}}')["x"]["y"] == 2

def test_parse_json_failure_raises():
    import pytest
    with pytest.raises(Exception):
        fa._parse_llm_json("no json here at all")


# ─── small numeric helpers ───
def test_fmt_pct_sign():
    assert fa._fmt_pct(2.0).startswith("+")
    assert fa._fmt_pct(-1.5).startswith("-")

def test_parse_projection_roundtrip():
    assert fa._parse_projection("+5.0%") == 5.0
    assert fa._parse_projection("-3.2%") == -3.2
    assert fa._parse_projection("N/A") == 0.0

def test_clamp_bounds():
    assert fa._clamp(150) == 100
    assert fa._clamp(-10) == 0
    assert fa._clamp(42) == 42


# ─── routing ───
def test_route_stock_by_company():
    r = fa.route_query("Analyze Nvidia before earnings")
    assert r["domain"] == "stocks" and r["subject"] == "NVDA"

def test_route_nba_team():
    assert fa.route_query("What are the Lakers' chances tonight?")["domain"] == "sports"

def test_route_out_of_scope():
    assert fa.route_query("What's the weather in Tokyo?")["domain"] == "out_of_scope"

def test_route_blacklist_not_ticker():
    # "AI" is a common word, must not be treated as a ticker on its own.
    assert fa.route_query("how does AI work")["domain"] == "out_of_scope"


# ─── grader: pure verdict logic ───
def test_grade_stock_verdict():
    assert grader.grade_stock_verdict("BUY NVDA", 100, 105) is True
    assert grader.grade_stock_verdict("BUY NVDA", 100, 95) is False
    assert grader.grade_stock_verdict("SELL TSLA", 100, 95) is True
    assert grader.grade_stock_verdict("AVOID META", 100, 95) is True   # AVOID graded like SELL
    assert grader.grade_stock_verdict("AVOID META", 100, 110) is False
    assert grader.grade_stock_verdict("HOLD AAPL", 100, 100.5) is True  # within 1%
    assert grader.grade_stock_verdict("HOLD AAPL", 100, 108) is False
    assert grader.grade_stock_verdict("REVIEW XYZ", 100, 105) is None

def test_predicted_team_win():
    assert grader.predicted_team_win("LAKERS WINS") is True
    assert grader.predicted_team_win("SPURS LOSES") is False
    assert grader.predicted_team_win("YES") is True
    assert grader.predicted_team_win("NO") is False
    assert grader.predicted_team_win("maybe later") is None


def test_grader_importable_without_supabase():
    """Importing grader for its pure helpers (backtest.py, the leaderboard) must
    not require Supabase config or call sys.exit at import time. Runs in a temp
    cwd with the env unset so no .env is picked up."""
    import subprocess
    import sys as _sys
    import tempfile
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = {k: v for k, v in os.environ.items()
           if k not in ("SUPABASE_URL", "SUPABASE_KEY")}
    env["PYTHONPATH"] = repo
    with tempfile.TemporaryDirectory() as d:   # cwd with no .env to load
        r = subprocess.run(
            [_sys.executable, "-c",
             "import grader; assert callable(grader.grade_stock_verdict); print('OK')"],
            capture_output=True, text=True, env=env, cwd=d)
    assert r.returncode == 0, f"grader import exited: {r.stderr}"
    assert "OK" in r.stdout


# ─── calibration ───
def test_parse_confidence():
    assert grader.parse_confidence("62%") == 0.62
    assert grader.parse_confidence("85") == 0.85
    assert grader.parse_confidence("0.7") == 0.7
    assert grader.parse_confidence(None) is None
    assert grader.parse_confidence("n/a") is None

def test_brier_score():
    assert grader.brier_score([]) is None
    perfect = [{"confidence": "100%", "actual_result": True},
               {"confidence": "100%", "actual_result": False}]
    # one perfect (0), one confidently wrong (1) → mean 0.5
    assert grader.brier_score(perfect) == 0.5
    allgood = [{"confidence": "100%", "actual_result": True}] * 3
    assert grader.brier_score(allgood) == 0.0
    coin = [{"confidence": "50%", "actual_result": True},
            {"confidence": "50%", "actual_result": False}]
    assert grader.brier_score(coin) == 0.25

def test_reliability_buckets():
    rows = [{"confidence": "62%", "actual_result": True},
            {"confidence": "68%", "actual_result": False},
            {"confidence": "95%", "actual_result": True}]
    buckets = grader.reliability_buckets(rows)
    by_label = {b["label"]: b for b in buckets}
    assert by_label["60–70%"]["n"] == 2
    assert by_label["60–70%"]["hit_rate"] == 50.0
    assert by_label["90–100%"]["n"] == 1
    assert by_label["90–100%"]["hit_rate"] == 100.0

def test_reliability_buckets_cover_conviction_floor():
    # Stock conviction floors at 45%, so a 45–49% call must land in a bucket
    # (the first edge used to start at 0.50 and silently dropped these).
    buckets = grader.reliability_buckets([{"confidence": "47%", "actual_result": True}])
    assert "45–50%" in {b["label"] for b in buckets}


# ─── directional news sentiment ───
def test_keyword_sentiment_direction():
    pos = fa._keyword_sentiment([{"title": "Company beats earnings, stock surges to record"}])
    neg = fa._keyword_sentiment([{"title": "Lawsuit and probe trigger downgrade, shares plunge"}])
    assert pos > 0
    assert neg < 0
    assert fa._keyword_sentiment([]) == 0


# ─── market regime ───
def test_regime_score_calm_vs_stressed():
    calm = fa._regime_score(vix=13, oil_5d=0.5, spx_20d=3.0)
    stressed = fa._regime_score(vix=30, oil_5d=10.0, spx_20d=-5.0)
    assert calm < 40 and fa._regime_label(calm) == "RISK-ON"
    assert stressed > 60 and fa._regime_label(stressed) == "RISK-OFF"

def test_regime_score_clamped():
    assert 0 <= fa._regime_score(vix=99, oil_5d=50, spx_20d=-50) <= 100
    assert 0 <= fa._regime_score(vix=5, oil_5d=0, spx_20d=40) <= 100


# ─── external tilt folded into the signal ───
def _tech():
    return {"alpha_factors": {"momentum": 50, "valuation": 50, "sentiment": 50},
            "projections": {"one_week": "0%", "one_month": "0%"}, "annualized_vol": 20}

def test_bullish_news_raises_score():
    base = fa.compute_stock_signal(_tech(), {"sentiment": 0}, ticker="X")
    bull = fa.compute_stock_signal(_tech(), {"sentiment": 90}, ticker="X")
    assert bull["signal_score"] > base["signal_score"]

def test_riskoff_regime_lowers_score():
    base = fa.compute_stock_signal(_tech(), {"sentiment": 0}, ticker="X")
    riskoff = fa.compute_stock_signal(_tech(), {"sentiment": 0}, ticker="X",
                                      regime={"regime_score": 90})
    assert riskoff["signal_score"] < base["signal_score"]

def test_external_adjustment_capped():
    extreme = fa.compute_stock_signal(_tech(), {"sentiment": 100}, ticker="X",
                                      regime={"regime_score": 0})
    assert abs(extreme["components"]["external_adj"]) <= 12.0


# ─── grounded conviction / confidence ───
def test_conviction_aligned_vs_conflicting():
    tech = {"alpha_factors": {"sentiment": 90}, "projections": {"one_month": "+8%"}}
    aligned = fa.compute_conviction({"signal_score": 80}, tech, {"sentiment": 80})
    # all four reads bullish, strong score → high conviction
    assert aligned["aligned"] == aligned["total"] == 4
    assert aligned["confidence"] >= 65

    conflict_tech = {"alpha_factors": {"sentiment": 90}, "projections": {"one_month": "-8%"}}
    conflict = fa.compute_conviction({"signal_score": 52}, conflict_tech, {"sentiment": -80})
    assert conflict["confidence"] <= 60  # split signals stay humble

def test_conviction_bounds_and_neutral():
    neutral = fa.compute_conviction({"signal_score": 50},
                                    {"alpha_factors": {"sentiment": 50}, "projections": {"one_month": "0%"}},
                                    {"sentiment": 0})
    assert neutral["confidence"] == 50 and neutral["total"] == 0
    # confidence never escapes the humble band
    for s in (0, 25, 50, 75, 100):
        c = fa.compute_conviction({"signal_score": s},
                                  {"alpha_factors": {"sentiment": s}, "projections": {"one_month": f"{s-50}%"}},
                                  {"sentiment": s - 50})
        assert 45 <= c["confidence"] <= 72

def test_nba_data_quality():
    q, note = fa.nba_data_quality({}, [{"Team_PTS": 110}])
    assert q == "no_game" and note  # no scheduled game → illustrative
    q, note = fa.nba_data_quality({"opponent_id": 1}, [])
    assert q == "no_recent" and note  # game but no stats
    q, note = fa.nba_data_quality({"opponent_id": 1}, [{"Team_PTS": 110}])
    assert q == "ok" and note == ""


def test_nba_confidence():
    assert fa.nba_confidence(0.5) == 50
    assert fa.nba_confidence(0.95) == fa.nba_confidence(0.05)  # symmetric in edge
    assert 60 <= fa.nba_confidence(0.23) <= 75
    assert fa.nba_confidence(0.99) <= 80  # clamped
    assert fa.nba_confidence(0.8) > fa.nba_confidence(0.65)  # monotonic


# ─── robustness: bounded cache + judge survives LLM outage ───
def test_response_cache_is_bounded():
    fa._response_cache.clear()
    for i in range(fa._RESPONSE_CACHE_MAX + 50):
        fa._cache_put(f"k{i}", "v")
    assert len(fa._response_cache) <= fa._RESPONSE_CACHE_MAX
    # newest keys survive, oldest evicted (FIFO)
    assert fa._cache_get("k0") is None
    assert fa._cache_get(f"k{fa._RESPONSE_CACHE_MAX + 49}") == "v"


def test_stocks_judge_survives_llm_outage(monkeypatch):
    def _boom(*a, **k):
        raise RuntimeError("all providers down")
    # The stock judge narrates via call_debate_agent (same path as the debaters
    # and the NBA judge); a total outage must fall back to a data-driven summary.
    monkeypatch.setattr(fa, "call_debate_agent", _boom)
    monkeypatch.setattr(fa, "log_prediction", lambda *a, **k: None)
    tech = {"alpha_factors": {"momentum": 60, "valuation": 40, "sentiment": 70},
            "projections": {"one_day": "0%", "one_week": "+1%", "one_month": "+3%", "one_year": "+10%"},
            "annualized_vol": 25, "rsi_14": 55}
    signal = fa.compute_stock_signal(tech, {"sentiment": 10, "risk_score": 20}, ticker="NVDA")
    ctx = {"ticker": "NVDA", "name": "NVIDIA", "data_summary": "x", "vol_summary": "",
           "price_history": [{"Date": "2026-01-01", "Close": 100, "Volume": 1}],
           "technicals": tech, "catalysts": {"sentiment": 10, "risk_score": 20}, "signal": signal}
    res = fa.run_stocks_judge(ctx, "Analyze NVDA")
    # verdict == the grounded signal verdict; summary is a non-empty fallback (no crash)
    assert res["verdict"] == signal["model_verdict"]
    assert res["summary"]
    assert res["confidence"].endswith("%")


# ─── backtest harness (price-only, point-in-time helpers) ───
import backtest as bt

def test_backtest_tally_grades_and_follows():
    # A BUY that rose 3% should grade correct and contribute +3% follow-return.
    tl = bt.Tally("t")
    tl.add("BUY NVDA", 0.03)
    tl.add("SELL NVDA", -0.02)   # short a fall → correct, +2% follow-return
    assert tl.n == 2 and tl.hits == 2
    import numpy as _np
    assert _np.mean(tl.signed_returns) > 0

def test_bt_rsi_direction():
    assert bt.rsi_from_closes(list(range(1, 60))) > 70      # monotonic up
    assert bt.rsi_from_closes(list(range(60, 1, -1))) < 30  # monotonic down
    assert bt.rsi_from_closes([1, 2, 3]) == 50.0            # too short → neutral

def test_bt_gbm_projection_sign():
    rising = [100 * (1.01 ** i) for i in range(60)]
    falling = [100 * (0.99 ** i) for i in range(60)]
    up, ann = bt.gbm_projections(rising)
    down, _ = bt.gbm_projections(falling)
    assert up["one_week"] > 0 and ann >= 0
    assert down["one_week"] < 0

def test_bt_build_technicals_neutralizes_fundamentals():
    tech = bt.build_technicals([100 * (1.005 ** i) for i in range(80)])
    assert tech["alpha_factors"]["valuation"] == 50    # not reconstructable historically
    assert tech["alpha_factors"]["sentiment"] == 50
    assert 0 <= tech["alpha_factors"]["momentum"] <= 100
    assert set(tech["projections"]) >= {"one_day", "one_week", "one_month", "one_year"}

def test_bt_baseline_grades_correct_on_riser():
    rising = [100 * (1.01 ** i) for i in range(60)]
    t = bt.Tally("baseline")
    for i in range(0, len(rising) - 5, 5):
        t.add("BUY X", rising[i + 5] / rising[i] - 1.0)
    assert t.n > 0 and t.hits == t.n   # always-BUY is always right on a monotonic riser

def test_bt_trend_and_meanrev_signals():
    rising = [100 * (1.01 ** i) for i in range(60)]      # uptrend, high RSI
    falling = [100 * (0.99 ** i) for i in range(60)]     # downtrend, low RSI
    assert bt.trend_verdict(rising, "X") == "BUY X"      # above SMA + positive momentum
    assert bt.trend_verdict(falling, "X") == "SELL X"
    assert bt.meanrev_verdict(rising, "X") == "SELL X"   # overbought → fade
    assert bt.meanrev_verdict(falling, "X") == "BUY X"   # oversold → fade


# ─── watchlist persistence (pure helpers) ───
def test_watchlist_toggle_and_membership():
    e1 = {"domain": "stocks", "subject": "NVDA", "label": "NVIDIA (NVDA)"}
    e2 = {"domain": "sports", "subject": "Lakers", "label": "Los Angeles Lakers"}
    items = fa.toggle_watchlist([], e1)          # add
    assert fa.in_watchlist(items, "stocks", "nvda")  # case-insensitive
    items = fa.toggle_watchlist(items, e2)        # add second
    assert len(items) == 2
    items = fa.toggle_watchlist(items, e1)        # remove first
    assert len(items) == 1
    assert not fa.in_watchlist(items, "stocks", "NVDA")
    assert fa.in_watchlist(items, "sports", "Lakers")

def test_watchlist_key_normalizes():
    assert fa.watchlist_key("stocks", " nvda ") == fa.watchlist_key("stocks", "NVDA")
    assert fa.watchlist_key("stocks", "NVDA") != fa.watchlist_key("sports", "NVDA")

def test_watchlist_save_is_atomic(tmp_path, monkeypatch):
    p = tmp_path / "watchlist.json"
    monkeypatch.setattr(fa, "WATCHLIST_PATH", str(p))
    fa.save_watchlist([{"domain": "stocks", "subject": "NVDA"}])
    assert fa.load_watchlist() == [{"domain": "stocks", "subject": "NVDA"}]
    # the temp file is renamed into place, never left behind
    assert not (tmp_path / "watchlist.json.tmp").exists()


# ─── alerts: verdict-flip detection (pure) + orchestration ───
import alerts as al

def test_verdict_side_reads_stock_verb_and_nba_outcome():
    assert al.verdict_side("STRONG BUY NVDA") == "BUY-side"
    assert al.verdict_side("BUY AAPL") == "BUY-side"
    assert al.verdict_side("HOLD MSFT") == "HOLD"
    assert al.verdict_side("AVOID XYZ") == "SELL-side"
    assert al.verdict_side("SELL TSLA") == "SELL-side"
    assert al.verdict_side("LAKERS WINS") == "WIN"
    assert al.verdict_side("SPURS LOSES") == "LOSE"
    # leading verb wins over a ticker that contains an outcome word
    assert al.verdict_side("BUY WIN") == "BUY-side"
    assert al.verdict_side("???") is None

def test_detect_flip():
    assert al.detect_flip("BUY NVDA", "SELL NVDA") is True
    assert al.detect_flip("HOLD AAPL", "BUY AAPL") is True
    assert al.detect_flip("LAKERS WINS", "LAKERS LOSES") is True
    assert al.detect_flip("BUY NVDA", "STRONG BUY NVDA") is False   # same side
    assert al.detect_flip("BUY NVDA", "BUY NVDA") is False
    assert al.detect_flip(None, "BUY NVDA") is False                # first sighting
    assert al.detect_flip("", "SELL NVDA") is False

def test_run_alerts_detects_flip_and_notifies(monkeypatch):
    monkeypatch.setattr(al, "load_watchlist",
                        lambda: [{"domain": "stocks", "subject": "NVDA", "label": "NVIDIA (NVDA)"}])
    monkeypatch.setattr(al, "load_state", lambda: {"stocks:NVDA": {"verdict": "BUY NVDA"}})
    monkeypatch.setattr(al, "current_stock_verdict", lambda s: "SELL NVDA")
    monkeypatch.setattr(al, "save_state", lambda state: None)
    sent = []
    monkeypatch.setattr(al, "notify", lambda subj, body: sent.append(subj) or True)
    al.run_alerts(dry_run=False)   # not dry → notify fires (stubbed, no real email)
    assert any("flipped to SELL NVDA" in s for s in sent)

def test_run_alerts_dry_suppresses_email(monkeypatch):
    monkeypatch.setattr(al, "load_watchlist",
                        lambda: [{"domain": "stocks", "subject": "NVDA", "label": "NVIDIA"}])
    monkeypatch.setattr(al, "load_state", lambda: {"stocks:NVDA": {"verdict": "BUY NVDA"}})
    monkeypatch.setattr(al, "current_stock_verdict", lambda s: "SELL NVDA")
    sent = []
    monkeypatch.setattr(al, "notify", lambda subj, body: sent.append(subj) or True)
    al.run_alerts(dry_run=True)   # dry → flip detected but notify must NOT fire
    assert sent == []

def test_run_alerts_no_flip_when_side_unchanged(monkeypatch):
    monkeypatch.setattr(al, "load_watchlist",
                        lambda: [{"domain": "stocks", "subject": "NVDA", "label": "NVIDIA"}])
    monkeypatch.setattr(al, "load_state", lambda: {"stocks:NVDA": {"verdict": "BUY NVDA"}})
    monkeypatch.setattr(al, "current_stock_verdict", lambda s: "STRONG BUY NVDA")
    monkeypatch.setattr(al, "save_state", lambda state: None)
    sent = []
    monkeypatch.setattr(al, "notify", lambda subj, body: sent.append(subj) or True)
    al.run_alerts(dry_run=False)
    assert sent == []   # BUY → STRONG BUY is the same side, not a flip

def test_supabase_flips_finds_side_changes():
    rows = [
        {"domain": "stocks", "target": "NVDA", "llm_verdict": "BUY NVDA", "created_at": "2026-06-10T00:00:00Z"},
        {"domain": "stocks", "target": "NVDA", "llm_verdict": "SELL NVDA", "created_at": "2026-06-12T00:00:00Z"},
        {"domain": "stocks", "target": "AAPL", "llm_verdict": "BUY AAPL", "created_at": "2026-06-11T00:00:00Z"},
        {"domain": "stocks", "target": "AAPL", "llm_verdict": "STRONG BUY AAPL", "created_at": "2026-06-12T00:00:00Z"},
        {"domain": "sports", "target": "Lakers", "llm_verdict": "LAKERS WINS", "created_at": "2026-06-12T00:00:00Z"},
    ]
    flips = al.supabase_flips(rows)
    by_key = {f["key"]: f for f in flips}
    assert "stocks:NVDA" in by_key                       # BUY → SELL flipped
    assert by_key["stocks:NVDA"]["prev"] == "BUY NVDA"
    assert by_key["stocks:NVDA"]["new"] == "SELL NVDA"
    assert "stocks:AAPL" not in by_key                   # BUY → STRONG BUY same side
    assert "sports:LAKERS" not in by_key                 # only one row → not enough history


# ─── kronos guardrails (pure) ───
import kronos_engine as ke

def test_kronos_clamp_pct():
    assert ke._clamp_pct(-77.0, 25.0) == -25.0   # SOXL's impossible -77% day → clamped
    assert ke._clamp_pct(90.0, 60.0) == 60.0
    assert ke._clamp_pct(10.0, 25.0) == 10.0     # in-band values pass through

def test_kronos_max_daily_move():
    assert round(ke._max_daily_move([100, 130, 100]), 4) == 0.30   # +30% is the worst step
    assert round(ke._max_daily_move([100, 110, 121]), 4) == 0.10
    assert ke._max_daily_move([100]) == 0.0

def test_is_leveraged_etf():
    assert fa.is_leveraged_etf("Direxion Daily Semiconductor Bull 3X Shares") is True
    assert fa.is_leveraged_etf("ProShares UltraPro QQQ") is True
    assert fa.is_leveraged_etf("Apple Inc.") is False
    assert fa.is_leveraged_etf("") is False


# ─── live-data regressions: blank Yahoo rows, finished NBA games, dead LLMs ───
import types as _t
import numpy as np
import pandas as pd

def _bars(closes, start="2026-01-02"):
    idx = pd.bdate_range(start, periods=len(closes), tz="America/New_York")
    return pd.DataFrame({"Close": closes}, index=idx)

def test_blank_last_close_does_not_max_out_projections():
    closes = [100 + (i % 3) for i in range(60)]
    clean = fa.compute_technicals(None, {}, hist_1y=_bars(closes))
    blank = fa.compute_technicals(None, {}, hist_1y=_bars(closes + [np.nan]))
    assert blank == clean   # NaN used to pin every projection to its +cap

def test_grader_waits_instead_of_grading_a_blank_close(monkeypatch):
    # 5th trading day is blank → not gradeable yet, rather than a permanent miss.
    hist = _bars([100, 101, 102, 103, 104, np.nan], start="2026-06-01")
    monkeypatch.setattr(grader.yf, "Ticker", lambda t: _t.SimpleNamespace(history=lambda **k: hist))
    row = {"target": "X", "created_at": "2026-06-01T15:00:00+00:00", "llm_verdict": "BUY X"}
    assert grader.grade_stocks(row) is None

def test_next_game_skips_finished_and_live_games(monkeypatch):
    statuses = iter([3, 2, 1])   # final, in progress, scheduled
    monkeypatch.setattr(fa.scoreboardv2, "ScoreboardV2", lambda **k: None)
    monkeypatch.setattr(fa.time, "sleep", lambda s: None)
    monkeypatch.setattr(fa, "_extract_game_info",
                        lambda b, t: ("label", {"status_id": next(statuses)}))
    _, info = fa._find_next_nba_game(1)
    assert info["status_id"] == 1

def _fake_llms(monkeypatch, groq_text, gemini):
    msg = _t.SimpleNamespace(message=_t.SimpleNamespace(content=groq_text))
    monkeypatch.setattr(fa, "groq_client", _t.SimpleNamespace(chat=_t.SimpleNamespace(
        completions=_t.SimpleNamespace(create=lambda **k: _t.SimpleNamespace(choices=[msg])))))
    monkeypatch.setattr(fa, "gemini_client", _t.SimpleNamespace(
        models=_t.SimpleNamespace(generate_content=gemini)))

def test_empty_groq_reply_falls_back_and_is_not_cached(monkeypatch):
    fa._response_cache.clear()
    _fake_llms(monkeypatch, "", lambda **k: _t.SimpleNamespace(text="from gemini"))
    assert fa.generate("p") == "from gemini"
    assert fa._cache_get("p") == "from gemini"

def test_debate_survives_a_retired_gemini_model(monkeypatch):
    def _gone(**k):
        raise fa.genai_errors.ClientError(404, {"error": {"message": "model retired"}})
    _fake_llms(monkeypatch, "Groq says buy.", _gone)
    assert fa.call_debate_agent("p", "Bull") == "Groq says buy."
