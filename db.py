"""Supabase client + prediction logging (the truth-loop write path)."""
import os
from datetime import datetime, timezone

from supabase import create_client

import config  # noqa: F401

_sb_url = os.environ.get("SUPABASE_URL")
_sb_key = os.environ.get("SUPABASE_KEY")
supabase_client = create_client(_sb_url, _sb_key) if (_sb_url and _sb_key) else None
# ─── SUPABASE TRUTH LOOP ───
def log_prediction(domain: str, target: str, llm_verdict: str,
                   confidence: str = None, summary: str = None,
                   quant_probability: float = None,
                   event_date: str = None, metadata: dict = None,
                   horizon_days: int = None) -> None:
    """Push a prediction row to Supabase. Fails silently if not configured.

    Newer deployments can add event_date/metadata columns. Older tables still
    work because we retry with the original minimal schema if the insert fails.
    """
    if not supabase_client:
        print("   ⚠️ Supabase not configured — skipping prediction log.")
        return
    # Dedupe: one prediction per domain/target per UTC day, or repeat queries
    # would flood the leaderboard with identical rows. Best-effort only.
    try:
        today_start = datetime.now(timezone.utc).replace(
            hour=0, minute=0, second=0, microsecond=0).isoformat()
        existing = (supabase_client.table("predictions").select("id")
                    .eq("domain", domain).eq("target", target)
                    .gte("created_at", today_start).limit(1).execute())
        if existing.data:
            print(f"   ♻️ {domain}/{target} already logged today — skipping duplicate.")
            return
    except Exception:
        pass
    row = {
        "domain": domain,
        "target": target,
        "llm_verdict": llm_verdict,
        "confidence": confidence,
        "summary": summary,
        "quant_probability": quant_probability,
    }
    if event_date:
        row["event_date"] = event_date
    if metadata:
        row["metadata"] = metadata
    if horizon_days is not None:
        row["horizon_days"] = horizon_days
    try:
        supabase_client.table("predictions").insert(row).execute()
        print(f"   📝 Prediction logged to Supabase ({domain}/{target})")
    except Exception as e:
        if event_date or metadata or horizon_days is not None:
            try:
                minimal = {k: row[k] for k in (
                    "domain", "target", "llm_verdict", "confidence",
                    "summary", "quant_probability"
                )}
                supabase_client.table("predictions").insert(minimal).execute()
                print("   📝 Prediction logged without optional metadata columns.")
                return
            except Exception as fallback_error:
                print(f"   ⚠️ Supabase insert failed: {fallback_error}")
                return
        print(f"   ⚠️ Supabase insert failed: {e}")

