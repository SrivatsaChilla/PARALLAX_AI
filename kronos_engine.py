"""Kronos neural-forecast engine wrapper.

Isolates all PyTorch / Kronos specifics from the rest of the app and lazy-loads
the model so the normal ("quant") path never imports torch. Uses the vendored
Kronos-small checkpoint (see kronos_model/, MIT licensed).
"""

import threading

import numpy as np
import pandas as pd

TOKENIZER_REPO = "NeoQuasar/Kronos-Tokenizer-base"
MODEL_REPO = "NeoQuasar/Kronos-small"
MAX_CONTEXT = 512
LOOKBACK = 400          # historical bars fed to the model (<= MAX_CONTEXT)
PRED_LEN = 30           # business days forecast horizon

_LOCK = threading.Lock()
_PREDICTOR = None
_FORCE_CPU = False


def _fmt_pct(value: float) -> str:
    return f"+{value:.1f}%" if value >= 0 else f"{value:.1f}%"


# ── Physical-sanity bounds ──
# Kronos can emit impossible outputs (e.g. a -77% single day) on extreme or
# leveraged series. Clamp the reported horizons to realistic bands and flag the
# forecast as unreliable when the path implies a physically impossible daily move.
KRONOS_DAILY_LIMIT = 0.25                            # ~exchange circuit-breaker ceiling for one day
KRONOS_HORIZON_CAP = {0: 25.0, 4: 60.0, 20: 80.0}    # max |%| by forecast-day index (1D / 1W / 1M)


def _clamp_pct(raw: float, cap: float) -> float:
    return max(-cap, min(cap, raw))


def _max_daily_move(closes) -> float:
    """Largest single-step |return| in a price path, as a fraction."""
    c = [float(x) for x in closes]
    moves = [abs(c[i] / c[i - 1] - 1.0) for i in range(1, len(c)) if c[i - 1]]
    return max(moves) if moves else 0.0


def kronos_available() -> bool:
    """True if torch + the vendored Kronos package import cleanly."""
    try:
        import torch  # noqa: F401
        from kronos_model import KronosPredictor  # noqa: F401
        return True
    except Exception:
        return False


def _build_predictor(force_cpu: bool = False):
    import torch
    from kronos_model import Kronos, KronosTokenizer, KronosPredictor

    tokenizer = KronosTokenizer.from_pretrained(TOKENIZER_REPO)
    model = Kronos.from_pretrained(MODEL_REPO)

    device = None
    if force_cpu:
        device = "cpu"
    elif not torch.cuda.is_available() and not (
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    ):
        device = "cpu"
    # else: let KronosPredictor auto-pick cuda/mps

    return KronosPredictor(model, tokenizer, device=device, max_context=MAX_CONTEXT)


def _get_predictor(force_cpu: bool = False):
    """Load the Kronos predictor once and cache it (downloads weights on first call)."""
    global _PREDICTOR
    if _PREDICTOR is None or force_cpu:
        with _LOCK:
            if _PREDICTOR is None or force_cpu:
                _PREDICTOR = _build_predictor(force_cpu=force_cpu)
    return _PREDICTOR


def _run_predict(hist_df: pd.DataFrame, pred_len: int):
    """Prepare inputs and run a single Kronos forecast. Returns the prediction DataFrame."""
    df = hist_df.tail(LOOKBACK).copy()
    df.index = pd.to_datetime(df.index)

    x_df = pd.DataFrame({
        "open": df["Open"].astype(float).values,
        "high": df["High"].astype(float).values,
        "low": df["Low"].astype(float).values,
        "close": df["Close"].astype(float).values,
        "volume": df["Volume"].astype(float).values,
    })
    x_timestamp = pd.Series(df.index)
    last_date = df.index[-1]
    y_timestamp = pd.Series(
        pd.bdate_range(last_date + pd.Timedelta(days=1), periods=pred_len)
    )

    predictor = _get_predictor(force_cpu=_FORCE_CPU)
    # Serialize inference — the predictor is a shared singleton and torch
    # models aren't safe for concurrent forward passes across sessions.
    with _LOCK:
        return predictor.predict(
            df=x_df,
            x_timestamp=x_timestamp,
            y_timestamp=y_timestamp,
            pred_len=pred_len,
            T=1.0,
            top_p=0.9,
            # Kronos samples stochastically; averaging 3 paths keeps repeat
            # forecasts for the same ticker stable instead of jumping around.
            sample_count=3,
            verbose=False,
        )


def kronos_forecast(hist_df: pd.DataFrame, pred_len: int = PRED_LEN) -> dict:
    """Run a Kronos forecast on daily OHLCV history.

    hist_df: yfinance daily bars with Open/High/Low/Close/Volume and a DatetimeIndex.
    Returns a dict with the forecast path, 1D/1W/1M projections, and a summary line.
    """
    global _FORCE_CPU
    if hist_df is not None and not hist_df.empty:
        hist_df = hist_df.dropna(subset=["Close"])   # Yahoo's blank current-day row
    if hist_df is None or hist_df.empty or len(hist_df) < 30:
        return {"error": "Not enough history for a Kronos forecast."}

    last_close = float(hist_df["Close"].iloc[-1])

    try:
        pred_df = _run_predict(hist_df, pred_len)
    except Exception as e:
        # MPS can choke on certain ops — retry once pinned to CPU.
        if not _FORCE_CPU:
            print(f"   ⚠️ Kronos forecast failed ({e}); retrying on CPU…")
            _FORCE_CPU = True
            try:
                pred_df = _run_predict(hist_df, pred_len)
            except Exception as e2:
                return {"error": f"Kronos forecast failed: {e2}"}
        else:
            return {"error": f"Kronos forecast failed: {e}"}

    closes = pred_df["close"].astype(float).values
    dates = list(pd.to_datetime(pred_df.index))

    def horizon_pct(k: int) -> float:
        idx = min(k, len(closes) - 1)
        raw = (closes[idx] / last_close - 1.0) * 100.0
        return _clamp_pct(raw, KRONOS_HORIZON_CAP.get(k, 100.0))

    proj_1d = horizon_pct(0)
    proj_1w = horizon_pct(4)    # 5th trading day
    proj_1m = horizon_pct(20)   # 21st trading day

    projections = {
        "one_day": _fmt_pct(proj_1d),
        "one_week": _fmt_pct(proj_1w),
        "one_month": _fmt_pct(proj_1m),
    }

    forecast_path = [
        {"Date": d.strftime("%Y-%m-%d"),
         "Close": round(float(pred_df["close"].iloc[i]), 2),
         "High": round(float(pred_df["high"].iloc[i]), 2),
         "Low": round(float(pred_df["low"].iloc[i]), 2)}
        for i, d in enumerate(dates)
    ]

    direction = "higher" if proj_1m >= 0 else "lower"
    summary = (
        f"Kronos-small (neural OHLCV model) forecasts {direction} prices over the next "
        f"~6 weeks from {len(hist_df.tail(LOOKBACK))} days of history: "
        f"1-day {projections['one_day']}, 1-week {projections['one_week']}, "
        f"1-month {projections['one_month']} versus the last close of ${last_close:.2f}."
    )

    # Flag physically impossible model output (the tell of a broken forecast on
    # an extreme/leveraged series). Reported horizons above are already clamped.
    max_daily = _max_daily_move([last_close] + list(closes))
    reliable = max_daily <= KRONOS_DAILY_LIMIT
    warning = ("" if reliable else
               f"Kronos implied a {max_daily * 100:.0f}% single-day move — physically "
               f"impossible, so this forecast is unreliable and shown clamped.")

    return {
        "projections": projections,
        "forecast_path": forecast_path,
        "last_close": round(last_close, 2),
        "summary": summary,
        "reliable": reliable,
        "warning": warning,
    }
