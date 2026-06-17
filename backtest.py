"""Backtest harness — replay the price-driven engine on historical dates and
grade instantly against known forward prices.

Honest scope: news sentiment, macro regime, and yfinance fundamentals (P/E,
52-wk, analyst consensus) can't be reconstructed point-in-time, so they're
neutralized. This measures the PRICE core — RSI/momentum, GBM projections,
volatility risk, and (optionally) Kronos — using the real scoring code
(`compute_stock_signal`) and the real grader (`grade_stock_verdict`).

This is a measurement tool. It never writes to Supabase.

Usage:
    python backtest.py                          # quant + kronos, default tickers
    python backtest.py --no-kronos              # fast, quant + baseline only
    python backtest.py --tickers NVDA --max 8   # exercise the kronos path
"""
import argparse

import numpy as np
import yfinance as yf

from first_agent import compute_stock_signal
from grader import grade_stock_verdict

MIN_HISTORY = 60   # closes required before a date is backtestable


# ─── point-in-time price math (mirrors stocks.compute_technicals) ───
def rsi_from_closes(closes, window: int = 14) -> float:
    closes = np.asarray(closes, dtype=float)
    if len(closes) < window + 1:
        return 50.0
    deltas = np.diff(closes)
    gains = np.where(deltas > 0, deltas, 0.0)
    losses = np.where(deltas < 0, -deltas, 0.0)
    avg_gain = np.mean(gains[:window])
    avg_loss = np.mean(losses[:window])
    for i in range(window, len(gains)):
        avg_gain = (avg_gain * (window - 1) + gains[i]) / window
        avg_loss = (avg_loss * (window - 1) + losses[i]) / window
    if avg_loss == 0:
        return 100.0
    rs = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rs))


def gbm_projections(closes) -> tuple:
    """Drift-based projections + annualized vol, identical to compute_technicals."""
    closes = np.asarray(closes, dtype=float)
    daily_returns = np.diff(closes) / closes[:-1]
    recent = daily_returns[-30:] if len(daily_returns) >= 30 else daily_returns
    mu_long = float(np.mean(daily_returns))
    mu_recent = float(np.mean(recent))
    sigma = float(np.std(recent))

    DAILY_DRIFT_CAP, DRIFT_SHRINK = 0.004, 0.6
    HORIZON_CAP = {1: 6.0, 5: 12.0, 21: 25.0, 252: 60.0}

    def project(days, recent_weight):
        mu = recent_weight * mu_recent + (1 - recent_weight) * mu_long
        mu = max(-DAILY_DRIFT_CAP, min(DAILY_DRIFT_CAP, mu * DRIFT_SHRINK))
        drift = mu - 0.5 * sigma ** 2
        raw = (np.exp(drift * days) - 1) * 100
        cap = HORIZON_CAP.get(days, 100.0)
        return max(-cap, min(cap, raw))

    projs = {"one_day": project(1, 0.80), "one_week": project(5, 0.70),
             "one_month": project(21, 0.55), "one_year": project(252, 0.25)}
    return projs, round(sigma * np.sqrt(252) * 100, 2)


def _fmt_pct(v: float) -> str:
    return f"+{v:.1f}%" if v >= 0 else f"{v:.1f}%"


def build_technicals(closes, kronos_proj: dict = None) -> dict:
    """Point-in-time technicals dict shaped like stocks.compute_technicals output.
    valuation/sentiment are neutral (50) — not reconstructable historically."""
    rsi = rsi_from_closes(closes)
    projs, ann_vol = gbm_projections(closes)
    proj_str = {k: _fmt_pct(v) for k, v in projs.items()}
    if kronos_proj:  # kronos overrides the short horizons (mirrors live Kronos mode)
        proj_str.update({k: kronos_proj[k] for k in ("one_day", "one_week", "one_month")
                         if k in kronos_proj})
    return {
        "alpha_factors": {"momentum": int(round(rsi)), "valuation": 50, "sentiment": 50},
        "projections": proj_str,
        "annualized_vol": ann_vol,
        "rsi_14": round(rsi, 2),
    }


# ─── strategy verdicts ───
def quant_verdict(closes, ticker: str) -> str:
    sig = compute_stock_signal(build_technicals(closes), catalysts={}, ticker=ticker, regime=None)
    return sig["model_verdict"]


def _sma(closes, n: int) -> float:
    closes = np.asarray(closes, dtype=float)
    return float(np.mean(closes[-n:])) if len(closes) >= n else float(np.mean(closes))


def trend_verdict(closes, ticker: str) -> str:
    """Trend-following: long above the 50-day SMA with positive 1-month momentum."""
    closes = np.asarray(closes, dtype=float)
    if len(closes) < 50:
        return f"HOLD {ticker}"
    price = float(closes[-1])
    sma50 = _sma(closes, 50)
    ret20 = (closes[-1] / closes[-21] - 1.0) if len(closes) > 21 else 0.0
    if price > sma50 and ret20 > 0:
        return f"BUY {ticker}"
    if price < sma50 and ret20 < 0:
        return f"SELL {ticker}"
    return f"HOLD {ticker}"


def meanrev_verdict(closes, ticker: str) -> str:
    """Mean-reversion: fade RSI extremes (buy oversold, sell overbought)."""
    rsi = rsi_from_closes(closes)
    if rsi < 30:
        return f"BUY {ticker}"
    if rsi > 70:
        return f"SELL {ticker}"
    return f"HOLD {ticker}"


def kronos_verdict(hist_slice, closes, ticker: str):
    """Returns a verdict using Kronos projections, or None if Kronos unavailable."""
    from kronos_engine import kronos_forecast
    k = kronos_forecast(hist_slice)
    if k.get("error"):
        return None
    sig = compute_stock_signal(build_technicals(closes, kronos_proj=k["projections"]),
                               catalysts={}, ticker=ticker, regime=None)
    return sig["model_verdict"]


# ─── aggregation ───
class Tally:
    def __init__(self, name):
        self.name = name
        self.n = self.hits = self.holds = 0
        self.signed_returns = []   # return if you followed the call (long/short/flat)

    def add(self, verdict, ret):
        correct = grade_stock_verdict(verdict, 100.0, 100.0 * (1 + ret))
        if correct is None:
            return
        self.n += 1
        if correct:
            self.hits += 1
        v = verdict.upper()
        if "HOLD" in v:
            self.holds += 1
            self.signed_returns.append(0.0)
        elif "SELL" in v or "AVOID" in v:
            self.signed_returns.append(-ret)
        else:  # BUY / STRONG BUY
            self.signed_returns.append(ret)

    def row(self):
        acc = (self.hits / self.n * 100) if self.n else 0.0
        avg_ret = (np.mean(self.signed_returns) * 100) if self.signed_returns else 0.0
        return (f"  {self.name:<10} n={self.n:<4} acc={acc:5.1f}%  "
                f"holds={self.holds:<4} avg-follow-return={avg_ret:+.2f}%")


def run_backtest(tickers, step, horizon, use_kronos, max_kronos, hist_cache=None, quiet=False):
    base = Tally("baseline")
    quant = Tally("quant")
    trend = Tally("trend")
    meanrev = Tally("meanrev")
    kronos = Tally("kronos")
    kronos_runs = 0
    hist_cache = hist_cache if hist_cache is not None else {}
    for t in tickers:
        hist = hist_cache.get(t)
        if hist is None:
            try:
                hist = yf.Ticker(t).history(period="2y").dropna(subset=["Close"])
            except Exception as e:
                print(f"  ⚠️ {t}: history fetch failed ({e})")
                continue
            hist_cache[t] = hist
        closes = hist["Close"].values
        if len(closes) < MIN_HISTORY + horizon + 1:
            print(f"  ⚠️ {t}: not enough history")
            continue
        n_dates = 0
        for i in range(MIN_HISTORY, len(closes) - horizon, step):
            past = closes[: i + 1]                       # data through date T (no lookahead)
            ret = closes[i + horizon] / closes[i] - 1.0  # actual forward move
            base.add(f"BUY {t}", ret)
            quant.add(quant_verdict(past, t), ret)
            trend.add(trend_verdict(past, t), ret)
            meanrev.add(meanrev_verdict(past, t), ret)
            if use_kronos and kronos_runs < max_kronos:
                kv = kronos_verdict(hist.iloc[: i + 1], past, t)
                if kv:
                    kronos.add(kv, ret)
                    kronos_runs += 1
            n_dates += 1
        if not quiet:
            print(f"  ✓ {t}: {n_dates} as-of dates")

    print("\n" + "=" * 64)
    print(f"BACKTEST RESULTS  (horizon={horizon}d, step={step})")
    print("=" * 64)
    for tally in (base, quant, trend, meanrev):
        print(tally.row())
    if use_kronos:
        print(kronos.row() + f"   [{kronos_runs} kronos forecasts]")
    print("=" * 64)
    print("acc = % of calls graded correct · avg-follow-return = mean return")
    print("from acting on each call (long BUY / short SELL / flat HOLD).")
    print("Beat the baseline to show edge. News/regime/valuation are neutralized.")
    return hist_cache


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Backtest the price-driven engine (no Supabase writes).")
    ap.add_argument("--tickers", default="AAPL,NVDA,TSLA,MSFT")
    ap.add_argument("--step", type=int, default=15, help="trading days between as-of dates")
    ap.add_argument("--horizon", type=int, default=5, help="grading horizon in trading days")
    ap.add_argument("--horizons", default="", help="comma list to sweep, e.g. 5,21,63 (overrides --horizon)")
    ap.add_argument("--no-kronos", action="store_true", help="skip the (slow) Kronos strategy")
    ap.add_argument("--max", type=int, default=24, help="cap on Kronos forecasts (runtime)")
    args = ap.parse_args()
    tickers = [t.strip().upper() for t in args.tickers.split(",") if t.strip()]
    if args.horizons.strip():
        horizons = [int(h) for h in args.horizons.split(",") if h.strip()]
        cache = {}
        for h in horizons:
            cache = run_backtest(tickers, args.step, h, not args.no_kronos, args.max,
                                 hist_cache=cache, quiet=True)
    else:
        run_backtest(tickers, args.step, args.horizon, not args.no_kronos, args.max)
