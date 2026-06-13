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
