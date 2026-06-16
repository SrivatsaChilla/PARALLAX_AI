"""Pure quant math: clamps, formatting, the stock signal, and conviction.

No external dependencies — deterministic functions only.
"""
def _clamp(value: float, low: float = 0, high: float = 100) -> float:
    return max(low, min(high, value))


def _fmt_pct(value: float) -> str:
    return f"+{value:.1f}%" if value >= 0 else f"{value:.1f}%"


def _parse_projection(value: str) -> float:
    try:
        return float(str(value).replace("%", "").replace("+", ""))
    except Exception:
        return 0.0


# Each external signal can move the score by up to its weight; the combined
# news + regime adjustment is capped to ±EXTERNAL_CAP so outside info nudges
# the quant fundamentals rather than overriding them.
NEWS_W = 12.0
REGIME_W = 12.0
EXTERNAL_CAP = 12.0


def compute_stock_signal(technicals: dict, catalysts: dict = None, ticker: str = "",
                         regime: dict = None) -> dict:
    """Build a deterministic sidebar signal from quant data, not LLM wording.

    When ``ticker`` is supplied the ``model_verdict`` is suffixed with it
    (e.g. ``"BUY NVDA"``) so the sidebar matches the explicit Judge format.
    ``catalysts['sentiment']`` (−100..100) and ``regime['regime_score']``
    (0-100 risk-off) apply a capped directional tilt to the score."""
    catalysts = catalysts or {}
    regime = regime or {}
    alpha = technicals.get("alpha_factors", {})
    momentum = float(alpha.get("momentum", 50))
    valuation = float(alpha.get("valuation", 50))
    sentiment = float(alpha.get("sentiment", 50))
    one_week = _parse_projection(technicals.get("projections", {}).get("one_week", "0%"))
    one_month = _parse_projection(technicals.get("projections", {}).get("one_month", "0%"))
    annual_vol = float(technicals.get("annualized_vol", 0) or 0)
    catalyst_risk = float(catalysts.get("risk_score", 0) or 0)

    projection_score = _clamp(50 + one_week * 3.0 + one_month * 1.5)
    raw_score = (
        momentum * 0.25 +
        valuation * 0.25 +
        sentiment * 0.25 +
        projection_score * 0.25
    )
    risk_penalty = min(18, max(0, annual_vol - 35) * 0.25) + catalyst_risk * 0.12

    # ── External tilts: directional news + market regime (capped nudge) ──
    news_sent = float(catalysts.get("sentiment", 0) or 0)          # −100..100
    news_tilt = (news_sent / 100.0) * NEWS_W
    regime_tilt = 0.0
    if regime.get("regime_score") is not None:
        regime_tilt = -((float(regime["regime_score"]) - 50.0) / 50.0) * REGIME_W
    external_adj = max(-EXTERNAL_CAP, min(EXTERNAL_CAP, news_tilt + regime_tilt))

    signal_score = int(round(_clamp(raw_score - risk_penalty + external_adj)))

    if signal_score >= 72:
        model_verdict = "STRONG BUY"
    elif signal_score >= 58:
        model_verdict = "BUY"
    elif signal_score >= 45:
        model_verdict = "HOLD"
    elif signal_score >= 35:
        model_verdict = "AVOID"
    else:
        model_verdict = "SELL"

    if ticker:
        model_verdict = f"{model_verdict} {ticker.upper()}"

    confidence = int(round(_clamp(50 + abs(signal_score - 50) * 0.9, 35, 90)))
    return {
        "signal_score": signal_score,
        "model_verdict": model_verdict,
        "model_confidence": f"{confidence}%",
        "components": {
            "projection": int(round(projection_score)),
            "risk_penalty": round(risk_penalty, 1),
            "news_tilt": round(news_tilt, 1),
            "regime_tilt": round(regime_tilt, 1),
            "external_adj": round(external_adj, 1),
        },
    }


# ─── GROUNDED CONFIDENCE (replaces the LLM's inflated self-report) ───
# Ceiling is deliberately humble: Phase-1 grading showed the old LLM
# confidence said ~83% while hitting ~38%, so even fully-aligned signals
# top out at 72% here. Confidence rises with agreement AND signal strength.
CONVICTION_CEILING = 72
CONVICTION_FLOOR = 45


def compute_conviction(signal: dict, technicals: dict = None,
                       catalysts: dict = None, kronos: dict = None) -> dict:
    """Grounded confidence from how strongly independent signals agree.

    Reads four directional signals (quant score, projection, news sentiment,
    analyst view) as -1/0/+1, then scales confidence by their agreement and
    the quant score's distance from neutral. Returns a dict the UI can explain.
    """
    technicals = technicals or {}
    catalysts = catalysts or {}
    score = float(signal.get("signal_score", 50))

    reads = {}
    reads["quant"] = 1 if score > 53 else -1 if score < 47 else 0

    proj_src = (kronos or {}).get("projections") or technicals.get("projections", {})
    pm = _parse_projection(proj_src.get("one_month", "0%"))
    reads["projection"] = 1 if pm > 0.5 else -1 if pm < -0.5 else 0

    news = float(catalysts.get("sentiment", 0) or 0)
    reads["news"] = 1 if news > 10 else -1 if news < -10 else 0

    analyst = float(technicals.get("alpha_factors", {}).get("sentiment", 50))
    reads["analyst"] = 1 if analyst > 55 else -1 if analyst < 45 else 0

    nonzero = [v for v in reads.values() if v != 0]
    if not nonzero:
        return {"confidence": 50, "agreement": 0.0, "direction": 0,
                "aligned": 0, "total": 0, "reads": reads}

    pos = sum(1 for v in nonzero if v > 0)
    neg = len(nonzero) - pos
    direction = 1 if pos >= neg else -1
    aligned = max(pos, neg)
    agreement = aligned / len(nonzero)          # 0.5 .. 1.0
    strength = abs(score - 50) / 50.0           # 0 .. 1

    conf = 50 + (agreement - 0.5) / 0.5 * (0.4 + 0.6 * strength) * 22
    conf = int(round(max(CONVICTION_FLOOR, min(CONVICTION_CEILING, conf))))
    return {"confidence": conf, "agreement": round(agreement, 2),
            "direction": direction, "aligned": aligned, "total": len(nonzero),
            "reads": reads}

