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
# Built lazily inside run_grader() — importing this module for its pure verdict
# and calibration helpers (backtest.py, the Streamlit leaderboard) must never
# require Supabase config or exit the process.
def _get_supabase_client():
    sb_url = os.environ.get("SUPABASE_URL")
    sb_key = os.environ.get("SUPABASE_KEY")
    if not sb_url or not sb_key:
        print("❌ SUPABASE_URL and SUPABASE_KEY must be set in .env")
        sys.exit(1)
    return create_client(sb_url, sb_key)

# Minimum age before grading (hours)
MIN_AGE_HOURS = 1

# Cap nba_api calls (default 30s) so a slow/blocked endpoint fails fast in CI.
NBA_API_TIMEOUT = 10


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


# ─── CALIBRATION (how well confidence matches reality) ───
def parse_confidence(value) -> Optional[float]:
    """Parse a stated confidence ('62%', '0.62', 85) into a 0..1 probability, or None."""
    if value is None:
        return None
    try:
        f = float(str(value).replace("%", "").strip())
    except (ValueError, TypeError):
        return None
    if f > 1.0:
        f /= 100.0
    return max(0.0, min(1.0, f))


def brier_score(rows: list) -> Optional[float]:
    """Mean (prob - outcome)^2 over graded rows with a parseable confidence.

    0 = perfect, 0.25 = no skill (always 50/50), 1 = confidently wrong.
    Returns None if no usable rows.
    """
    pts = []
    for r in rows:
        p = parse_confidence(r.get("confidence"))
        outcome = r.get("actual_result")
        if p is None or outcome is None:
            continue
        pts.append((p - (1.0 if outcome else 0.0)) ** 2)
    return round(sum(pts) / len(pts), 4) if pts else None


def reliability_buckets(rows: list) -> list:
    """Bin graded rows by stated confidence and report actual hit-rate per bin.

    Returns dicts {label, low, high, n, avg_conf, hit_rate} for non-empty bins,
    so a calibrated model has hit_rate ≈ avg_conf in each.
    """
    # First bucket starts at 0.45: stock conviction floors at 45%, so a 45–49%
    # call must land somewhere instead of being silently dropped.
    edges = [(0.45, 0.5), (0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.01)]
    out = []
    for low, high in edges:
        confs, hits = [], []
        for r in rows:
            p = parse_confidence(r.get("confidence"))
            outcome = r.get("actual_result")
            if p is None or outcome is None:
                continue
            if low <= p < high:
                confs.append(p)
                hits.append(1.0 if outcome else 0.0)
        if confs:
            out.append({
                "label": f"{int(low*100)}–{int(min(high,1.0)*100)}%",
                "low": low, "high": high, "n": len(confs),
                "avg_conf": round(sum(confs) / len(confs) * 100, 1),
                "hit_rate": round(sum(hits) / len(hits) * 100, 1),
            })
    return out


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
    Grade a stocks prediction over its horizon: compare the close ~N trading
    days after the prediction to the prediction-day close (N = horizon_days,
    default 5). Waits (returns None) until that many trading days have elapsed.

    Returns True (AI correct), False (AI wrong), or None (can't grade yet).
    """
    ticker = row["target"]
    horizon = int(row.get("horizon_days") or 5)
    created = datetime.fromisoformat(row["created_at"].replace("Z", "+00:00"))
    pred_date = created.date()

    try:
        stock = yf.Ticker(ticker)
        # Wide calendar window to cover weekends/holidays within the horizon.
        start = pred_date - timedelta(days=3)
        end = pred_date + timedelta(days=horizon + 12)
        # Yahoo can return a blank row for the current day; it must not be graded.
        hist = stock.history(start=start.isoformat(), end=end.isoformat()).dropna(subset=["Close"])

        if hist.empty or len(hist) < 2:
            print(f"   ⏳ Not enough price data yet for {ticker}")
            return None

        hist.index = hist.index.tz_localize(None)  # strip tz for comparison
        on_or_before = hist.loc[hist.index.date <= pred_date]
        after = hist.loc[hist.index.date > pred_date]

        if on_or_before.empty:
            print(f"   ⏳ No baseline close yet for {ticker}")
            return None
        if len(after) < horizon:
            print(f"   ⏳ Waiting for {horizon}-day horizon on {ticker} "
                  f"({len(after)}/{horizon} trading days elapsed)")
            return None

        pred_close = float(on_or_before.iloc[-1]["Close"])
        graded_close = float(after.iloc[horizon - 1]["Close"])
        change_pct = (graded_close - pred_close) / pred_close

        verdict = row["llm_verdict"].upper().strip()
        correct = grade_stock_verdict(verdict, pred_close, graded_close)
        if correct is None:
            print(f"   ⚠️ Unknown verdict '{verdict}' for {ticker} — skipping")
            return None

        arrow = "📈" if change_pct >= 0 else "📉"
        print(f"   {arrow} {ticker} [{horizon}d]: {pred_close:.2f} → {graded_close:.2f} "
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
                season_type_all_star=season_type, timeout=NBA_API_TIMEOUT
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

    sb = _get_supabase_client()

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
