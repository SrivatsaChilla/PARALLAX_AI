"""
grader.py — Outcome Evaluator (The Grader)

Fetches ungraded predictions from Supabase, checks real-world outcomes
using yfinance (stocks) and nba_api (sports), then updates each row's
`actual_result` to TRUE (AI was right) or FALSE (AI was wrong).

Usage:
    python grader.py          # grade all pending predictions
    python grader.py --dry    # preview without writing to Supabase
"""

import os
import sys
import time
from datetime import datetime, timedelta, timezone, date
from typing import Optional

import yfinance as yf
from dotenv import load_dotenv
from supabase import create_client
from nba_api.stats.static import teams as nba_teams_static
from nba_api.stats.endpoints import teamgamelog

load_dotenv()

# ─── SUPABASE CLIENT ───
_sb_url = os.environ.get("SUPABASE_URL")
_sb_key = os.environ.get("SUPABASE_KEY")
if not _sb_url or not _sb_key:
    print("❌ SUPABASE_URL and SUPABASE_KEY must be set in .env")
    sys.exit(1)
sb = create_client(_sb_url, _sb_key)

# Minimum age before grading (hours)
MIN_AGE_HOURS = 1


# ─── PURE VERDICT LOGIC (unit-tested in tests/) ───
def grade_stock_verdict(verdict: str, pred_close: float, next_close: float) -> Optional[bool]:
    """Was the stock verdict right? True/False, or None if unrecognized.

    BUY → expects up, SELL/AVOID → expects down, HOLD → expects flat (±1%).
    """
    v = str(verdict).upper().strip()
    change_pct = (next_close - pred_close) / pred_close if pred_close else 0.0
    if "BUY" in v:
        return next_close > pred_close
    if "SELL" in v or "AVOID" in v:
        return next_close < pred_close
    if "HOLD" in v:
        return abs(change_pct) < 0.01
    return None


def predicted_team_win(verdict: str) -> Optional[bool]:
    """True if the verdict predicts a win, False a loss, None if unparseable.

    Handles the new '<TEAM> WINS/LOSES' format and legacy bare 'YES'/'NO'.
    """
    v = str(verdict).strip().upper()
    tokens = set(v.split())
    if v == "YES" or "WIN" in tokens or "WINS" in tokens:
        return True
    if v == "NO" or "LOSE" in tokens or "LOSES" in tokens:
        return False
    return None


def _parse_dateish(value: str) -> Optional[date]:
    if not value:
        return None
    text = str(value).replace("Z", "+00:00")
    try:
        return datetime.fromisoformat(text).date()
    except ValueError:
        pass
    try:
        return datetime.strptime(text[:10], "%Y-%m-%d").date()
    except ValueError:
        return None


# ─── NBA HELPERS (mirrors first_agent.py) ───
def _resolve_nba_team(name: str) -> Optional[dict]:
    """Fuzzy-match a name to nba_api team list."""
    all_teams = nba_teams_static.get_teams()
    s = name.lower()
    for t in all_teams:
        if s in (t["nickname"].lower(), t["city"].lower(),
                 t["full_name"].lower(), t["abbreviation"].lower()):
            return t
    for t in all_teams:
        if s in t["full_name"].lower() or t["nickname"].lower() in s:
            return t
    return None


# ─── STOCKS GRADING ───
def grade_stocks(row: dict) -> Optional[bool]:
    """
    Grade a stocks prediction by comparing next-trading-day close
    to prediction-day close.

    Returns True (AI correct), False (AI wrong), or None (can't grade yet).
    """
    ticker = row["target"]
    created = datetime.fromisoformat(row["created_at"].replace("Z", "+00:00"))
    pred_date = created.date()

    try:
        stock = yf.Ticker(ticker)
        # Fetch a window around the prediction date
        start = pred_date - timedelta(days=1)
        end = pred_date + timedelta(days=7)  # enough room for weekends
        hist = stock.history(start=start.isoformat(), end=end.isoformat())

        if hist.empty or len(hist) < 2:
            print(f"   ⏳ Not enough price data yet for {ticker}")
            return None

        # Find the close on (or just before) prediction date, and the next day
        hist.index = hist.index.tz_localize(None)  # strip tz for comparison
        on_or_before = hist.loc[hist.index.date <= pred_date]
        after = hist.loc[hist.index.date > pred_date]

        if on_or_before.empty or after.empty:
            print(f"   ⏳ Waiting for next trading day data for {ticker}")
            return None

        pred_close = float(on_or_before.iloc[-1]["Close"])
        next_close = float(after.iloc[0]["Close"])
        change_pct = (next_close - pred_close) / pred_close

        verdict = row["llm_verdict"].upper().strip()
        correct = grade_stock_verdict(verdict, pred_close, next_close)
        if correct is None:
            print(f"   ⚠️ Unknown verdict '{verdict}' for {ticker} — skipping")
            return None

        arrow = "📈" if change_pct >= 0 else "📉"
        print(f"   {arrow} {ticker}: {pred_close:.2f} → {next_close:.2f} "
              f"({change_pct:+.2%}) | Verdict: {verdict} → "
              f"{'✅ CORRECT' if correct else '❌ WRONG'}")
        return correct

    except Exception as e:
        print(f"   ⚠️ Error grading {ticker}: {e}")
        return None


# ─── SPORTS GRADING ───
def grade_sports(row: dict) -> Optional[bool]:
    """
    Grade a sports prediction by looking up the actual game result.

    Returns True (AI correct), False (AI wrong), or None (can't grade yet).
    """
    team_name = row["target"]
    created = datetime.fromisoformat(row["created_at"].replace("Z", "+00:00"))
    pred_date = _parse_dateish(row.get("event_date")) or created.date()

    team = _resolve_nba_team(team_name)
    if not team:
        print(f"   ⚠️ Could not resolve team '{team_name}' — skipping")
        return None

    team_id = team["id"]

    try:
        time.sleep(0.6)  # nba_api rate limit courtesy

        # Compute current NBA season dynamically
        today = date.today()
        if today.month >= 10:
            season_str = f"{today.year}-{str(today.year + 1)[2:]}"
        else:
            season_str = f"{today.year - 1}-{str(today.year)[2:]}"

        # Try playoffs first, then regular season
        for season_type in ["Playoffs", "Regular Season"]:
            log = teamgamelog.TeamGameLog(
                team_id=team_id, season=season_str,
                season_type_all_star=season_type
            )
            df = log.get_data_frames()[0]
            if not df.empty:
                break

        if df.empty:
            print(f"   ⏳ No game log found for {team_name}")
            return None

        # nba_api GAME_DATE format: "APR 28, 2026" or similar
        # Normalize to match our prediction date
        game_row = None
        for _, g in df.iterrows():
            try:
                gd = datetime.strptime(g["GAME_DATE"], "%b %d, %Y").date()
            except ValueError:
                try:
                    gd = datetime.strptime(g["GAME_DATE"], "%Y-%m-%d").date()
                except ValueError:
                    continue
            if gd == pred_date:
                game_row = g
                break

        if game_row is None:
            print(f"   ⏳ No game found for {team_name} on {pred_date}")
            return None

        wl = game_row.get("WL", "")
        team_won = wl == "W"
        predicted_win = predicted_team_win(row["llm_verdict"])
        if predicted_win is None:
            print(f"   ⚠️ Unknown sports verdict '{row['llm_verdict']}' for {team_name} — skipping")
            return None
        correct = team_won == predicted_win

        matchup = game_row.get("MATCHUP", "")
        print(f"   🏀 {team_name}: {matchup} → {wl} | "
              f"Predicted {'WIN' if predicted_win else 'LOSS'} → "
              f"{'✅ CORRECT' if correct else '❌ WRONG'}")
        return correct

    except Exception as e:
        print(f"   ⚠️ Error grading {team_name}: {e}")
        return None


# ─── MAIN ───
def run_grader(dry_run: bool = False):
    """Fetch ungraded predictions and score them against real outcomes."""
    print("=" * 60)
    print("🔍 OUTCOME EVALUATOR — The Grader")
    print("=" * 60)

    # Fetch ungraded rows
    cutoff = (datetime.now(timezone.utc) - timedelta(hours=MIN_AGE_HOURS)).isoformat()
    result = (
        sb.table("predictions")
        .select("*")
        .is_("actual_result", "null")
        .lt("created_at", cutoff)
        .order("created_at", desc=False)
        .execute()
    )
    rows = result.data

    if not rows:
        print(f"\n✅ No predictions to grade (older than {MIN_AGE_HOURS}h).")
        return

    print(f"\n📋 Found {len(rows)} ungraded prediction(s):\n")

    stats = {"graded": 0, "correct": 0, "wrong": 0, "skipped": 0}

    for i, row in enumerate(rows, 1):
        domain = row["domain"]
        target = row["target"]
        pred_id = row["id"]
        created = row["created_at"][:19]
        print(f"[{i}/{len(rows)}] {domain.upper()} | {target} | {created}")

        if domain == "stocks":
            result_val = grade_stocks(row)
        elif domain == "sports":
            result_val = grade_sports(row)
        else:
            print(f"   ⚠️ Unknown domain '{domain}' — skipping")
            stats["skipped"] += 1
            continue

        if result_val is None:
            stats["skipped"] += 1
            continue

        if dry_run:
            print(f"   🔸 DRY RUN — would set actual_result = {result_val}")
        else:
            try:
                sb.table("predictions").update(
                    {"actual_result": result_val}
                ).eq("id", pred_id).execute()
                print(f"   💾 Updated in Supabase: actual_result = {result_val}")
            except Exception as e:
                print(f"   ⚠️ Failed to update row {pred_id}: {e}")
                stats["skipped"] += 1
                continue

        stats["graded"] += 1
        if result_val:
            stats["correct"] += 1
        else:
            stats["wrong"] += 1

    # ── Summary ──
    print("\n" + "=" * 60)
    print("📊 GRADING SUMMARY")
    print("=" * 60)
    print(f"   Graded:  {stats['graded']}")
    print(f"   Correct: {stats['correct']} ✅")
    print(f"   Wrong:   {stats['wrong']} ❌")
    print(f"   Skipped: {stats['skipped']} ⏳")
    if stats["graded"] > 0:
        acc = stats["correct"] / stats["graded"] * 100
        print(f"   Accuracy: {acc:.1f}%")
    print("=" * 60)


if __name__ == "__main__":
    dry = "--dry" in sys.argv
    if dry:
        print("🔸 DRY RUN MODE — no writes to Supabase\n")
    run_grader(dry_run=dry)
