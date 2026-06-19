"""alerts.py — verdict-flip notifier.

Re-derives the deterministic verdict for each subject on your local watchlist,
compares it to the verdict last seen (stored in alerts_state.json), and notifies
you when a verdict flips (e.g. BUY → SELL, HOLD → BUY, or WINS → LOSES).

Detection uses the deterministic signal / win-probability — not the judge LLM —
so it's cheap and reproducible. Delivery is email via SMTP when
SMTP_HOST/SMTP_USER/SMTP_PASS/ALERT_TO are set; otherwise it prints to the
console (same "optional integration degrades gracefully" pattern as Supabase).

Two sources:
  - watchlist (default): re-derives each watched subject's verdict live and
    compares to local state. Run on a local cron (watchlist + state are local).
  - supabase: read-only scan of the recent prediction log for subjects whose
    latest logged verdict flipped from the previous one. Needs no local files,
    no LLM, no yfinance — so it runs in a GitHub Action (.github/workflows/alerts.yml).

    python alerts.py                      # local, check + notify + update state
    python alerts.py --dry                # local, report only (no email/state)
    python alerts.py --source supabase    # scan the prediction log for flips
"""
import os
import sys
import json
import smtplib
import argparse
from email.message import EmailMessage
from datetime import datetime, timezone, timedelta

from dotenv import load_dotenv

from first_agent import (load_watchlist, prepare_stocks_context, prepare_nba_context,
                         compute_stock_signal, fetch_market_regime, supabase_client)

load_dotenv()

STATE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "alerts_state.json")


# ─── PURE VERDICT-FLIP LOGIC (unit-tested) ───
def verdict_side(verdict: str):
    """Normalize a verdict to a directional side for flip comparison.

    Stocks read the LEADING verb (verdict is '<VERB> <TICKER>'); NBA reads the
    TRAILING outcome ('<TEAM> WINS/LOSES'). Checking the stock verb first avoids
    misreading tickers that happen to contain 'WIN'/'LOSE'. Returns one of
    'BUY-side' / 'HOLD' / 'SELL-side' / 'WIN' / 'LOSE', or None if unrecognized.
    """
    v = str(verdict).upper().strip()
    tokens = v.split()
    if not tokens:
        return None
    if v.startswith("STRONG BUY") or tokens[0] == "BUY":
        return "BUY-side"
    if tokens[0] in ("SELL", "AVOID"):
        return "SELL-side"
    if tokens[0] == "HOLD":
        return "HOLD"
    if tokens[-1] in ("WINS", "WIN"):
        return "WIN"
    if tokens[-1] in ("LOSES", "LOSE", "LOSS"):
        return "LOSE"
    return None


def detect_flip(old_verdict, new_verdict) -> bool:
    """True when the directional side changed. A first-ever sighting (no old
    verdict) is not a flip, and unrecognized verdicts never trigger one."""
    if not old_verdict:
        return False
    o, n = verdict_side(old_verdict), verdict_side(new_verdict)
    if o is None or n is None:
        return False
    return o != n


# ─── LOCAL STATE (last-seen verdict per subject) ───
def load_state() -> dict:
    try:
        with open(STATE_PATH) as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return {}


def save_state(state: dict) -> None:
    tmp = STATE_PATH + ".tmp"
    try:
        with open(tmp, "w") as f:
            json.dump(state, f, indent=2)
        os.replace(tmp, STATE_PATH)
    except OSError as e:
        print(f"   ⚠️ Could not save alerts state: {e}")
        try:
            os.remove(tmp)
        except OSError:
            pass


# ─── CURRENT VERDICT (deterministic — no judge LLM) ───
def current_stock_verdict(subject: str) -> str:
    ctx = prepare_stocks_context(subject, engine="quant")
    if ctx.get("error"):
        return ""
    regime = fetch_market_regime()
    signal = compute_stock_signal(ctx["technicals"], ctx["catalysts"],
                                  ticker=ctx["ticker"], regime=regime)
    return signal.get("model_verdict", "")


def current_nba_verdict(subject: str) -> str:
    ctx = prepare_nba_context(subject)
    if ctx.get("error"):
        return ""
    wp = ctx.get("win_probability", 0.5)
    short = ctx.get("team_short", str(subject).upper())
    return f"{short} {'WINS' if wp > 0.50 else 'LOSES'}"


# ─── DELIVERY (email if configured, else console) ───
def notify(subject_line: str, body: str) -> bool:
    """Send via SMTP if fully configured, otherwise print. Returns True if emailed."""
    host = os.environ.get("SMTP_HOST")
    user = os.environ.get("SMTP_USER")
    pw = os.environ.get("SMTP_PASS")
    to = os.environ.get("ALERT_TO") or user
    if not (host and user and pw and to):
        print(f"   📭 (no SMTP configured) {subject_line}\n      {body}")
        return False
    msg = EmailMessage()
    msg["Subject"] = subject_line
    msg["From"] = user
    msg["To"] = to
    msg.set_content(body)
    try:
        with smtplib.SMTP(host, int(os.environ.get("SMTP_PORT", "587")), timeout=15) as s:
            s.starttls()
            s.login(user, pw)
            s.send_message(msg)
        print(f"   📧 Emailed alert to {to}: {subject_line}")
        return True
    except Exception as e:
        print(f"   ⚠️ Email failed ({e}); printing instead:\n      {subject_line}\n      {body}")
        return False


def _emit(subject_line: str, body: str, dry_run: bool) -> None:
    """Send the alert, unless this is a dry run (then just show what would go out)."""
    if dry_run:
        print(f"   (dry) would notify: {subject_line}")
    else:
        notify(subject_line, body)


# ─── SUPABASE SOURCE (read-only scan of the prediction log) ───
def supabase_flips(rows: list) -> list:
    """Given prediction rows (domain, target, llm_verdict, created_at), find
    subjects whose latest logged verdict side differs from the previous one.
    Pure + unit-tested. Returns [{key, label, prev, new}]."""
    by_subject = {}
    for r in rows:
        key = f"{r.get('domain')}:{str(r.get('target', '')).upper()}"
        by_subject.setdefault(key, []).append(r)
    flips = []
    for key, rs in by_subject.items():
        rs = sorted(rs, key=lambda r: r.get("created_at", ""))   # oldest → newest
        if len(rs) < 2:
            continue
        prev_v, new_v = rs[-2].get("llm_verdict", ""), rs[-1].get("llm_verdict", "")
        if detect_flip(prev_v, new_v):
            flips.append({"key": key, "label": rs[-1].get("target", ""),
                          "prev": prev_v, "new": new_v})
    return flips


def _fetch_recent_predictions(days: int = 14) -> list:
    cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
    try:
        res = (supabase_client.table("predictions")
               .select("domain,target,llm_verdict,created_at")
               .gte("created_at", cutoff)
               .order("created_at", desc=False)
               .execute())
        return res.data or []
    except Exception as e:
        print(f"   ⚠️ Could not fetch predictions: {e}")
        return []


def run_supabase_alerts(dry_run: bool = False, days: int = 14):
    if not supabase_client:
        print("Supabase not configured — set SUPABASE_URL/SUPABASE_KEY. Nothing to check.")
        return
    rows = _fetch_recent_predictions(days)
    flips = supabase_flips(rows)
    subjects = {(r.get("domain"), r.get("target")) for r in rows}
    print("=" * 60)
    print(f"🔔 PREDICTION-LOG FLIP CHECK — last {days}d, {len(rows)} row(s), {len(subjects)} subject(s)")
    print("=" * 60)
    for f in flips:
        print(f"   🔔 FLIP {f['key']}: {f['prev']} → {f['new']}")
        subject_line = f"PARALLAX alert: {f['label']} flipped to {f['new']}"
        body = (f"{f['label']}\n\nLogged verdict changed: {f['prev']} → {f['new']}\n\n"
                f"— PARALLAX · research only, not financial advice")
        _emit(subject_line, body, dry_run)
    if dry_run:
        print("\n🔸 DRY RUN — no email sent.")
    print(f"\nChecked {len(subjects)} subject(s) · flips {len(flips)}.")


# ─── MAIN ───
def run_alerts(dry_run: bool = False):
    items = load_watchlist()
    if not items:
        print("No watchlist entries — nothing to check. Add names in the app (☆ Add to watchlist).")
        return

    print("=" * 60)
    print(f"🔔 VERDICT-FLIP CHECK — {len(items)} watched subject(s)")
    print("=" * 60)

    state = load_state()
    flips = []
    for entry in items:
        domain, subject = entry.get("domain"), entry.get("subject")
        if not subject:
            continue
        key = f"{domain}:{str(subject).upper()}"
        try:
            verdict = (current_stock_verdict(subject) if domain == "stocks"
                       else current_nba_verdict(subject))
        except Exception as e:
            print(f"   ⚠️ Could not evaluate {key}: {e}")
            continue
        if not verdict:
            print(f"   ⏭️  {key}: no verdict available — skipping.")
            continue
        prev = state.get(key, {}).get("verdict")
        flipped = detect_flip(prev, verdict)
        marker = "🔔 FLIP" if flipped else "•"
        print(f"   {marker} {key}: {prev or '(first sighting)'} → {verdict}")
        if flipped:
            flips.append((entry, prev, verdict))
        state[key] = {"verdict": verdict,
                      "checked_at": datetime.now(timezone.utc).isoformat()}

    for entry, prev, verdict in flips:
        label = entry.get("label") or entry.get("subject")
        subject_line = f"PARALLAX alert: {label} flipped to {verdict}"
        body = (f"{label}\n\nVerdict changed: {prev} → {verdict}\n\n"
                f"Re-run the analysis in PARALLAX for the full breakdown.\n"
                f"— PARALLAX · research only, not financial advice")
        _emit(subject_line, body, dry_run)

    if dry_run:
        print("\n🔸 DRY RUN — state not written, no email sent.")
    else:
        save_state(state)
    print(f"\nChecked {len(items)} · flips {len(flips)}.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="PARALLAX verdict-flip alerts.")
    ap.add_argument("--dry", action="store_true",
                    help="report only — no email, no state write")
    ap.add_argument("--source", choices=["watchlist", "supabase"], default="watchlist",
                    help="watchlist: re-derive verdicts locally; supabase: scan the prediction log")
    ap.add_argument("--days", type=int, default=14,
                    help="supabase source: look back this many days")
    args = ap.parse_args()
    if args.source == "supabase":
        run_supabase_alerts(dry_run=args.dry, days=args.days)
    else:
        run_alerts(dry_run=args.dry)
