import streamlit as st
import streamlit.components.v1 as components
import time, os, html, numpy as np, pandas as pd, plotly.graph_objects as go
from datetime import datetime, timezone
from first_agent import (route_query, resolve_ticker, supabase_client,
                         prepare_stocks_context, run_stocks_judge, call_debate_agent,
                         prepare_nba_context, run_nba_judge,
                         fetch_market_regime, compute_stock_signal,
                         load_watchlist, save_watchlist, in_watchlist, toggle_watchlist)

APP_VERSION = "4.0"   # single source for the header + footer version string

st.set_page_config(page_title="PARALLAX", page_icon="◆", layout="wide", initial_sidebar_state="auto")
_CSS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "styles.css")
with open(_CSS_PATH) as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
# Viewport meta for proper mobile rendering
st.markdown('<meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no">', unsafe_allow_html=True)

H = lambda html: st.markdown(html, unsafe_allow_html=True)

def step_html(status, text):
    return f'<div class="pstep"><span class="pdot {status}"></span> {text}</div>'

def make_chart(fig, **kw):
    d = dict(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(showgrid=False, color="#3f3f46", tickfont=dict(family="JetBrains Mono", color="#a1a1aa", size=10)),
        yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.05)", zeroline=False,
                   color="#3f3f46", tickfont=dict(family="JetBrains Mono", color="#a1a1aa", size=10)),
        margin=dict(l=40,r=20,t=40,b=30), font=dict(family="Inter", color="#fafafa", size=11),
        hoverlabel=dict(bgcolor="#131316", bordercolor="#38bdf8",
            font=dict(family="JetBrains Mono", color="#fafafa", size=12)))
    d.update(kw); fig.update_layout(**d)
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

def verdict_class(v):
    """Map a verdict string to a sidebar glow state: pos / neg / neu."""
    v = str(v).upper()
    if any(k in v for k in ("STRONG BUY", "BUY", "WINS", "WIN ")) and "AVOID" not in v:
        return "pos"
    if any(k in v for k in ("SELL", "AVOID", "LOSES", "LOSE ")):
        return "neg"
    return "neu"

def err_html(msg, limit=240):
    """Error card with the message escaped and truncated — raw exceptions can
    contain HTML (e.g. Cloudflare error pages) that must never render."""
    text = " ".join(str(msg).split())[:limit]
    return f'<div class="err-card"><strong>[ERR]</strong> {html.escape(text)}</div>'

def render_gauge(score, label="AI SCORE", pos_at=58, neu_at=45):
    # Color bands mirror the verdict thresholds so a BUY never shows an amber
    # ring: stocks use the signal's BUY(>=58)/HOLD(>=45) cutoffs; NBA passes
    # 50/50 for a binary WINS/LOSES gauge.
    color = "#22c55e" if score >= pos_at else "#f59e0b" if score >= neu_at else "#ef4444"
    fig = go.Figure(go.Pie(values=[score, 100-score], hole=0.78,
        marker=dict(colors=[color, "rgba(255,255,255,0.05)"],
                    line=dict(color="rgba(0,0,0,0)", width=0)),
        textinfo="none", hoverinfo="skip", sort=False, direction="clockwise"))
    fig.update_layout(showlegend=False, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10,r=10,t=10,b=10), height=200, width=200,
        annotations=[dict(text=f"<b>{score}</b>", x=0.5, y=0.55, font_size=36,
                          font_color=color, font_family="JetBrains Mono", showarrow=False),
                     dict(text=label, x=0.5, y=0.38, font_size=10,
                          font_color="#52525b", font_family="JetBrains Mono", showarrow=False)])
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

def render_alpha_bar(label, value):
    value = max(0, min(100, value))
    color = "#22c55e" if value >= 65 else "#f59e0b" if value >= 40 else "#ef4444"
    H(f'<div class="alpha-row"><div class="alpha-label">{label}</div>'
      f'<div class="alpha-value" style="color:{color}">{value}</div></div>'
      f'<div class="alpha-bar-track"><div class="alpha-bar-fill" '
      f'style="width:{value}%;background:linear-gradient(90deg,{color}b3,{color});'
      f'box-shadow:0 0 10px {color}59"></div></div>')

def render_sentiment_bar(value, rationale=""):
    """Directional bar centered at 0: bullish (green, right) vs bearish (red, left). value −100..100."""
    value = max(-100, min(100, int(value)))
    color = "#22c55e" if value > 8 else "#ef4444" if value < -8 else "#a1a1aa"
    label = "BULLISH" if value > 8 else "BEARISH" if value < -8 else "NEUTRAL"
    half = abs(value) / 2  # 0..50% of full track width
    left = (50 - half) if value < 0 else 50
    H(f'<div class="alpha-row"><div class="alpha-label">News Sentiment</div>'
      f'<div class="alpha-value" style="color:{color}">{label} {value:+d}</div></div>'
      f'<div class="senti-track"><div class="senti-mid"></div>'
      f'<div class="senti-fill" style="left:{left}%;width:{half}%;background:{color};box-shadow:0 0 10px {color}80"></div></div>')
    if rationale:
        H(f'<div class="senti-rationale">{html.escape(str(rationale))}</div>')

def debate_msg(agent, round_label, text):
    icons = {"BULL": "▲", "BEAR": "▼", "JUDGE": "⚖"}
    css = agent.lower()
    safe_text = html.escape(str(text)).replace("\n", "<br>")
    return (f'<div class="debate-msg {css}">'
            f'<div class="debate-msg-header">{icons.get(agent,"")} {agent} — {round_label}</div>'
            f'<div class="debate-msg-body">{safe_text}</div></div>')

def typing_html(agent):
    return f'<div class="debate-typing"><span class="typing-dot"></span><span class="typing-dot"></span><span class="typing-dot"></span> {agent} is thinking…</div>'

def auto_scroll():
    # Cosmetic only — wrapped so a future Streamlit removal of components.html
    # (deprecated) degrades to "no auto-scroll" instead of crashing the run.
    try:
        components.html('<script>window.parent.document.querySelector(".main")'
            '.scrollTo({top:window.parent.document.querySelector(".main").scrollHeight,behavior:"smooth"});</script>', height=0)
    except Exception:
        pass

# ─── CACHED FETCHERS (errors raise so they are never cached) ───
@st.cache_data(ttl=300, show_spinner=False)
def fetch_stocks_ctx(ticker, engine):
    ctx = prepare_stocks_context(ticker, engine=engine)
    if ctx.get("error"):
        raise RuntimeError(ctx.get("summary", f"Could not fetch data for {ticker}."))
    return ctx

@st.cache_data(ttl=300, show_spinner=False)
def fetch_nba_ctx(subject):
    ctx = prepare_nba_context(subject)
    if ctx.get("error"):
        raise RuntimeError(ctx.get("summary", f"Could not fetch NBA data for {subject}."))
    return ctx

@st.cache_data(ttl=3600, show_spinner=False)
def cached_ticker(subject):
    return resolve_ticker(subject)

@st.cache_data(ttl=600, show_spinner=False)
def cached_regime():
    # Market-wide backdrop (VIX/oil/S&P) — shared across all tickers, 10-min TTL.
    return fetch_market_regime()

# ─── RESULT RENDERERS (shared by the live run and session-state replay) ───
def render_stocks_chart(ctx):
    raw = ctx.get("price_history", [])
    kronos = ctx.get("kronos")
    if not raw:
        return
    df = pd.DataFrame(raw); df["Date"] = pd.to_datetime(df["Date"])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["Date"],y=df["Close"],mode="lines",name="CLOSE",
        line=dict(color="#38bdf8",width=2),fill="tozeroy",fillcolor="rgba(56,189,248,0.04)"))
    if kronos and kronos.get("forecast_path"):
        kdf = pd.DataFrame(kronos["forecast_path"]); kdf["Date"] = pd.to_datetime(kdf["Date"])
        kx = [df["Date"].iloc[-1]] + list(kdf["Date"])
        last_c = df["Close"].iloc[-1]
        fig.add_trace(go.Scatter(x=list(kdf["Date"]),y=kdf["High"].tolist(),mode="lines",line=dict(width=0),showlegend=False,hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=list(kdf["Date"]),y=kdf["Low"].tolist(),mode="lines",line=dict(width=0),fill="tonexty",fillcolor="rgba(167,139,250,0.10)",showlegend=False,hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=kx,y=[last_c]+kdf["Close"].tolist(),
            mode="lines",name="KRONOS",line=dict(color="#a78bfa",width=1.8,dash="dot")))
        chart_title = "30D PRICE + KRONOS NEURAL FORECAST"
    else:
        x = np.arange(len(df))
        slope, intercept = np.polyfit(x, df["Close"].values, 1)
        fd = pd.bdate_range(df["Date"].iloc[-1]+pd.Timedelta(days=1), periods=7)
        fx = np.arange(len(df), len(df)+7); fc = slope*fx+intercept
        rs = np.std(df["Close"].values-(slope*x+intercept)); sp = rs*np.sqrt(np.arange(1,8))
        fig.add_trace(go.Scatter(x=list(fd),y=(fc+sp).tolist(),mode="lines",line=dict(width=0),showlegend=False,hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=list(fd),y=(fc-sp).tolist(),mode="lines",line=dict(width=0),fill="tonexty",fillcolor="rgba(56,189,248,0.06)",showlegend=False,hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=[df["Date"].iloc[-1]]+list(fd),y=[df["Close"].iloc[-1]]+fc.tolist(),
            mode="lines",name="FORECAST",line=dict(color="#a1a1aa",width=1.5,dash="dot")))
        chart_title = "30D PRICE + 7D FORECAST"
    fig.add_vline(x=df["Date"].iloc[-1],line_dash="dash",line_color="rgba(255,255,255,0.06)",line_width=1)
    make_chart(fig, title=dict(text=chart_title,font=dict(size=12,color="#a1a1aa",family="JetBrains Mono")),
        yaxis=dict(showgrid=False,tickprefix="$",tickfont=dict(family="JetBrains Mono",color="#a1a1aa")),
        height=340,showlegend=True,legend=dict(font=dict(color="#a1a1aa",size=10,family="JetBrains Mono"),bgcolor="rgba(0,0,0,0)",orientation="h",yanchor="bottom",y=1.02,xanchor="right",x=1))

def render_debate_panel(bull, bear, judge_summary):
    H('<div class="debate-live-panel"><div class="side-section-title">INDEPENDENT ANALYSES</div>')
    H(debate_msg("BULL","Independent Analysis",bull))
    H(debate_msg("BEAR","Independent Analysis",bear))
    H(debate_msg("JUDGE","Final Ruling",judge_summary))
    H('</div>')

def render_stocks_sidebar(ctx, result):
    tech = ctx.get("technicals", {})
    catalysts = ctx.get("catalysts", {})
    signal = result.get("signal", {})
    score_val = int(signal.get("signal_score", 50))
    H('<div class="gauge-section">'); render_gauge(score_val, "QUANT SCORE"); H('</div>')
    # Single source of truth for the verdict: the Judge's final ruling (also what
    # gets logged + graded). The QUANT SCORE gauge above is the raw 0-100 input.
    _v = result.get("verdict") or signal.get("model_verdict", "N/A")
    H(f'<div class="verdict-badge {verdict_class(_v)}">{html.escape(_v)}</div>')
    H(f'<div class="target-subject">Target Subject: {html.escape(ctx["name"])} ({html.escape(ctx["ticker"])})</div>')
    H(f'<div class="proj-row"><span class="proj-label">Confidence</span>'
      f'<span style="color:#a1a1aa;font-weight:600">{html.escape(result.get("confidence","N/A"))}</span></div>')
    # ── Signal agreement behind the (grounded) confidence ──
    conv = result.get("conviction", {})
    if conv.get("total"):
        dword = "bullish" if conv.get("direction", 0) > 0 else "bearish" if conv.get("direction", 0) < 0 else "mixed"
        acolor = "#22c55e" if conv["agreement"] >= 0.75 else "#f59e0b" if conv["agreement"] >= 0.5 else "#a1a1aa"
        H(f'<div class="proj-row"><span class="proj-label">Signal Agreement</span>'
          f'<span style="color:{acolor};font-weight:600">{conv["aligned"]}/{conv["total"]} {dword}</span></div>')
    # ── MARKET CONTEXT: macro regime + directional news sentiment ──
    regime = ctx.get("regime", {})
    if regime.get("available"):
        rlabel = regime.get("label", "NEUTRAL")
        rcolor = "#22c55e" if rlabel == "RISK-ON" else "#ef4444" if rlabel == "RISK-OFF" else "#f59e0b"
        H('<div class="side-section-title">MARKET CONTEXT <span style="font-size:0.55rem;color:#52525b">(macro backdrop)</span></div>')
        H(f'<div class="proj-row"><span class="proj-label">Regime</span>'
          f'<span style="color:{rcolor};font-weight:700">{html.escape(rlabel)} · {regime.get("regime_score",50)}/100</span></div>')
        H(f'<div class="proj-row"><span class="proj-label">VIX (fear)</span>'
          f'<span style="color:#a1a1aa;font-weight:600">{regime.get("vix","?")}</span></div>')
        for lbl, key in [("Oil 5d", "oil_5d"), ("S&P 20d", "spx_20d")]:
            v = regime.get(key, 0); c = "#22c55e" if v > 0 else "#ef4444" if v < 0 else "#a1a1aa"
            H(f'<div class="proj-row"><span class="proj-label">{lbl}</span>'
              f'<span style="color:{c};font-weight:600">{v:+.1f}%</span></div>')
    if catalysts:
        render_sentiment_bar(catalysts.get("sentiment", 0), catalysts.get("sentiment_rationale", ""))
    proj = result.get("projections",{})
    if any(v!="N/A" for v in proj.values()):
        H('<div class="side-section-title">PROJECTED OUTLOOK <span style="font-size:0.55rem;color:#52525b">(risk-adjusted drift)</span></div>')
        for k,lb in [("one_day","1-Day"),("one_week","1-Week"),("one_month","1-Month"),("one_year","1-Year")]:
            v=proj.get(k,"N/A"); c="#22c55e" if v.startswith("+") else "#ef4444" if v.startswith("-") else "#a1a1aa"
            H(f'<div class="proj-row"><span class="proj-label">{lb}</span><span style="color:{c};font-weight:600">{v}</span></div>')
    signal_components = signal.get("components", {})
    if signal_components:
        H('<div class="side-section-title">SIGNAL INPUTS <span style="font-size:0.55rem;color:#52525b">(computed)</span></div>')
        render_alpha_bar("Projection", signal_components.get("projection", 50))
        H(f'<div class="proj-row"><span class="proj-label">Risk Penalty</span>'
          f'<span style="color:#f59e0b;font-weight:600">-{signal_components.get("risk_penalty", 0)}</span></div>')
        ext = signal_components.get("external_adj")
        if ext is not None:
            ec = "#22c55e" if ext > 0 else "#ef4444" if ext < 0 else "#a1a1aa"
            H(f'<div class="proj-row"><span class="proj-label">News + Macro Tilt</span>'
              f'<span style="color:{ec};font-weight:600">{ext:+.1f}</span></div>')
    alpha = result.get("alpha_factors",{})
    H('<div class="side-section-title">ALPHA FACTORS <span style="font-size:0.55rem;color:#52525b">(computed)</span></div>')
    render_alpha_bar(f"Momentum (RSI {tech.get('rsi_14','?')})", alpha.get("momentum",50))
    render_alpha_bar("Valuation", alpha.get("valuation",50))
    render_alpha_bar("Analyst", alpha.get("sentiment",50))
    if catalysts:
        H('<div class="side-section-title">CATALYSTS</div>')
        render_alpha_bar("News Risk", catalysts.get("risk_score", 0))
        for item in catalysts.get("items", [])[:3]:
            title = html.escape(item.get("title", "Untitled"))
            source = html.escape(item.get("source", "News"))
            H(f'<div class="proj-row"><span class="proj-label">{source}</span>'
              f'<span style="color:#a1a1aa;font-size:0.72rem;text-align:right">{title}</span></div>')
    if tech.get("annualized_vol"):
        H(f'<div class="side-section-title">RISK</div>')
        H(f'<div class="proj-row"><span class="proj-label">Ann. Volatility</span>'
          f'<span style="color:#f59e0b;font-weight:600">{tech["annualized_vol"]}%</span></div>')

def render_nba_chart(ctx):
    raw = ctx.get("game_log_data",[])
    if not raw:
        return
    team_name = ctx["team_name"]
    df = pd.DataFrame(raw)
    at,ao = df["Team_PTS"].mean(), df["Opp_PTS"].mean()
    fig = go.Figure()
    fig.add_trace(go.Bar(x=df["Date"],y=df["Team_PTS"],name=team_name.upper(),marker_color="#38bdf8"))
    fig.add_trace(go.Bar(x=df["Date"],y=df["Opp_PTS"],name="OPPONENT",marker_color="rgba(255,255,255,0.06)"))
    fig.add_trace(go.Bar(x=["NEXT (PROJ)"],y=[at],marker_color="rgba(56,189,248,0.15)",marker_line=dict(color="#38bdf8",width=1.5),showlegend=False))
    fig.add_trace(go.Bar(x=["NEXT (PROJ)"],y=[ao],marker_color="rgba(255,255,255,0.03)",marker_line=dict(color="rgba(255,255,255,0.1)",width=1.5),showlegend=False))
    fig.update_xaxes(type="category")   # ISO dates would otherwise drop the "NEXT (PROJ)" bar
    fig.add_hline(y=at+ao,line_dash="dash",line_color="#a1a1aa",
        annotation_text=f"O/U {at+ao:.0f}",annotation_position="top left",
        annotation_font=dict(color="#a1a1aa",size=11,family="JetBrains Mono"))
    make_chart(fig, title=dict(text="RECENT GAMES + PROJECTION",font=dict(size=12,color="#a1a1aa",family="JetBrains Mono")),
        barmode="stack",height=340,yaxis=dict(showgrid=False,
        title=dict(text="POINTS",font=dict(family="JetBrains Mono",size=11,color="#52525b")),
        tickfont=dict(family="JetBrains Mono",color="#a1a1aa")),
        legend=dict(font=dict(color="#a1a1aa",size=10,family="JetBrains Mono"),bgcolor="rgba(0,0,0,0)"))

def render_nba_sidebar(ctx, result):
    catalysts = ctx.get("catalysts", {})
    wp = int(result.get("win_probability",0)*100)
    H('<div class="gauge-section">'); render_gauge(wp, "WIN PROB", pos_at=50, neu_at=50); H('</div>')
    H(f'<div class="verdict-badge {verdict_class(result["verdict"])}">{html.escape(result["verdict"])}</div>')
    H(f'<div class="target-subject">Target Subject: {html.escape(ctx["team_name"])}</div>')
    if result.get("illustrative") or ctx.get("data_quality") == "no_game":
        H('<div class="target-subject" style="color:#f59e0b">⚠ Illustrative — no live game</div>')
    H(f'<div class="proj-row"><span class="proj-label">Model Confidence</span>'
      f'<span style="color:#a1a1aa;font-weight:600">{html.escape(result.get("confidence","N/A"))}</span></div>')
    todays = ctx.get("todays_game","")
    next_game = ctx.get("next_game","")
    standing = ctx.get("standing","")
    if todays and todays != "No game scheduled today.":
        H(f'<div class="info-badge game-badge">TODAY · {html.escape(todays)}</div>')
    if next_game:
        H(f'<div class="info-badge game-badge">NEXT · {html.escape(next_game)}</div>')
    if standing and standing != "Standing unavailable.":
        H(f'<div class="info-badge standing-badge">RANK · {html.escape(standing)}</div>')
    alpha = result.get("alpha_factors",{})
    H('<div class="side-section-title">ALPHA FACTORS</div>')
    render_alpha_bar("Offense", alpha.get("offense",50))
    render_alpha_bar("Defense", alpha.get("defense",50))
    render_alpha_bar("Matchup", alpha.get("matchup",50))
    if catalysts:
        H('<div class="side-section-title">CATALYSTS</div>')
        render_alpha_bar("News Risk", catalysts.get("risk_score", 0))
        for item in catalysts.get("items", [])[:3]:
            title = html.escape(item.get("title", "Untitled"))
            source = html.escape(item.get("source", "News"))
            H(f'<div class="proj-row"><span class="proj-label">{source}</span>'
              f'<span style="color:#a1a1aa;font-size:0.72rem;text-align:right">{title}</span></div>')

def _share_filename(a):
    base = "".join(c for c in str(a.get("subject", "analysis")) if c.isalnum() or c in " -_").strip().replace(" ", "_")
    return f"parallax_{base or 'analysis'}"

def build_share_text(a):
    """Plain-text/markdown summary of an analysis — the most universally shareable form."""
    r, ctx = a["result"], a["ctx"]
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    out = [f"PARALLAX — {r.get('verdict', 'N/A')}"]
    if a["domain"] == "stocks":
        out.append(f"{ctx.get('name', a['subject'])} ({ctx.get('ticker', '')})")
        sig = r.get("signal", {})
        out.append(f"Confidence {r.get('confidence', '?')} · Quant score {sig.get('signal_score', '?')}/100")
        proj = r.get("projections", {})
        if any(v != "N/A" for v in proj.values()):
            out.append(f"Outlook: 1W {proj.get('one_week', '?')} · 1M {proj.get('one_month', '?')} · 1Y {proj.get('one_year', '?')}")
        conv = r.get("conviction", {})
        if conv.get("total"):
            d = "bullish" if conv["direction"] > 0 else "bearish" if conv["direction"] < 0 else "mixed"
            out.append(f"Signals: {conv['aligned']}/{conv['total']} {d}")
        reg = ctx.get("regime", {})
        if reg.get("available"):
            out.append(f"Market regime: {reg.get('label')}")
    else:
        out.append(f"{ctx.get('team_name', a['subject'])}")
        out.append(f"Win probability {int(r.get('win_probability', 0) * 100)}% · Confidence {r.get('confidence', '?')}")
        if r.get("illustrative"):
            out.append("(illustrative — no live game scheduled)")
        ng = r.get("next_game") or ctx.get("next_game")
        if ng:
            out.append(f"Next: {ng}")
    if r.get("summary"):
        out += ["", r["summary"]]
    out += ["", f"— PARALLAX · {ts} · research only, not financial advice"]
    return "\n".join(out)

def build_share_card_html(a):
    """Self-contained, on-brand HTML card — opens in any browser, easy to screenshot/share."""
    r, ctx = a["result"], a["ctx"]
    verdict = html.escape(str(r.get("verdict", "N/A")))
    vc = verdict_class(verdict)
    accent = {"pos": "#22c55e", "neg": "#ef4444", "neu": "#f59e0b"}[vc]
    ts = datetime.now(timezone.utc).strftime("%b %d, %Y")
    if a["domain"] == "stocks":
        subject = html.escape(f"{ctx.get('name', a['subject'])} ({ctx.get('ticker','')})")
        sig = r.get("signal", {})
        metric_label, metric_val = "QUANT SCORE", f"{sig.get('signal_score', '?')}/100"
        proj = r.get("projections", {})
        rows = [("1-Week", proj.get("one_week", "—")), ("1-Month", proj.get("one_month", "—")),
                ("1-Year", proj.get("one_year", "—"))]
    else:
        subject = html.escape(str(ctx.get("team_name", a["subject"])))
        metric_label, metric_val = "WIN PROB", f"{int(r.get('win_probability', 0) * 100)}%"
        rows = []
        ng = r.get("next_game") or ctx.get("next_game")
        if ng:
            rows.append(("Next game", html.escape(str(ng))[:48]))
        if r.get("illustrative"):
            rows.append(("Note", "illustrative — no live game"))
    rows_html = "".join(
        f'<div style="display:flex;justify-content:space-between;padding:6px 0;'
        f'border-bottom:1px solid #232328;font-size:13px"><span style="color:#a1a1aa">{html.escape(str(lb))}</span>'
        f'<span style="color:#fafafa;font-weight:600">{html.escape(str(v))}</span></div>'
        for lb, v in rows)
    summary = html.escape(str(r.get("summary", "")))
    conf = html.escape(str(r.get("confidence", "")))
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<style>body{{margin:0;background:#070709;font-family:'Inter',-apple-system,sans-serif;
display:flex;justify-content:center;padding:32px}}
.card{{width:520px;background:linear-gradient(180deg,#131316,#0d0d10);border:1px solid #232328;
border-radius:16px;padding:28px 30px;color:#fafafa;box-shadow:0 20px 60px -20px rgba(0,0,0,.6)}}
.brand{{font-family:'JetBrains Mono',monospace;font-size:12px;letter-spacing:.2em;color:#38bdf8}}
.verdict{{font-family:'JetBrains Mono',monospace;font-size:30px;font-weight:700;letter-spacing:.06em;
color:{accent};margin:10px 0 2px}}
.sub{{color:#a1a1aa;font-size:14px;margin-bottom:18px}}
.metric{{display:inline-block;background:rgba(255,255,255,.04);border:1px solid #232328;border-radius:10px;
padding:8px 14px;font-family:'JetBrains Mono',monospace;margin-bottom:18px}}
.metric b{{color:{accent};font-size:18px}} .metric span{{color:#595964;font-size:11px;letter-spacing:.12em}}
.summary{{font-size:14px;line-height:1.6;color:#d4d4d8;margin-top:14px}}
.ft{{margin-top:18px;font-family:'JetBrains Mono',monospace;font-size:10px;letter-spacing:.1em;color:#595964;text-transform:uppercase}}</style></head>
<body><div class="card">
<div class="brand">PARALLAX</div>
<div class="verdict">{verdict}</div>
<div class="sub">{subject} · confidence {conf}</div>
<div class="metric"><b>{metric_val}</b> <span>{metric_label}</span></div>
{rows_html}
<div class="summary">{summary}</div>
<div class="ft">{ts} · research only, not financial advice</div>
</div></body></html>"""

def render_share_section(a):
    """Download/copy controls for sharing a completed analysis."""
    text = build_share_text(a)
    card = build_share_card_html(a)
    fn = _share_filename(a)
    key = f"{a['domain']}_{a['subject']}"
    H('<div class="side-section-title" style="margin-top:1.5rem">SHARE THIS ANALYSIS</div>')
    c1, c2 = st.columns(2)
    with c1:
        st.download_button("⬇ Card (HTML)", data=card, file_name=f"{fn}.html",
                           mime="text/html", key=f"dlc_{key}", width="stretch")
    with c2:
        st.download_button("⬇ Summary (text)", data=text, file_name=f"{fn}.txt",
                           mime="text/plain", key=f"dlt_{key}", width="stretch")
    st.code(text, language=None)  # Streamlit renders a one-click copy button
    # ── Watchlist toggle ──
    ctx = a["ctx"]
    label = (f'{ctx.get("name", a["subject"])} ({ctx.get("ticker","")})'
             if a["domain"] == "stocks" else ctx.get("team_name", a["subject"]))
    entry = {"domain": a["domain"], "subject": a["subject"], "label": label,
             "query": a.get("query", ""), "added": datetime.now(timezone.utc).strftime("%Y-%m-%d")}
    saved = in_watchlist(load_watchlist(), a["domain"], a["subject"])
    def _toggle_wl(e):
        save_watchlist(toggle_watchlist(load_watchlist(), e))
    st.button("★ In watchlist — click to remove" if saved else "☆ Add to watchlist",
              key=f"wl_{key}", on_click=_toggle_wl, args=(entry,), width="stretch")

def render_saved_analysis(a):
    """Re-draw a completed analysis from session state (no API or LLM calls)."""
    H('<hr class="divider">')
    H(f'<div class="pstep"><span class="pdot done"></span> Last analysis — '
      f'<b>{html.escape(str(a.get("subject","")))}</b> · {html.escape(str(a.get("query",""))[:60])}</div>')
    col_main, col_side = st.columns([7, 3])
    if a["domain"] == "stocks":
        with col_main:
            render_stocks_chart(a["ctx"])
            render_debate_panel(a["bull"], a["bear"], a["result"].get("summary",""))
        with col_side:
            render_stocks_sidebar(a["ctx"], a["result"])
    else:
        with col_main:
            render_nba_chart(a["ctx"])
            render_debate_panel(a["bull"], a["bear"], a["result"].get("summary",""))
        with col_side:
            render_nba_sidebar(a["ctx"], a["result"])
    render_share_section(a)

if "history" not in st.session_state:
    st.session_state.history = []
if "mode" not in st.session_state:
    st.session_state.mode = "equities"
if "depth_mode" not in st.session_state:
    st.session_state.depth_mode = "regular"

def _load_hist(entry):
    st.session_state.last_analysis = entry

def render_query_log(slot):
    """Fill the QUERY LOG placeholder. Called at the END of the run so a brand-new
    analysis appears immediately, not one rerun late (the sidebar draws first)."""
    with slot.container():
        if st.session_state.history:
            for i, e in enumerate(reversed(st.session_state.history[-10:])):
                tag = "STK" if e["domain"] == "stocks" else "NBA"
                st.button(f"[{tag}] {e['subject']} — {e['query'][:32]}",
                          key=f"hist_{i}", width="stretch",
                          on_click=_load_hist, args=(e,), type="secondary")
        else:
            st.markdown("_no queries logged_")

# ─── SIDEBAR ───
query_log_slot = None
with st.sidebar:
    st.markdown("### PARALLAX")
    page = st.radio("nav", ["NEW ANALYSIS", "WATCHLIST", "LEADERBOARD"],
                    label_visibility="collapsed", key="nav")
    st.markdown("---")
    if page == "NEW ANALYSIS":
        st.markdown("### QUERY LOG")
        query_log_slot = st.empty()
    st.markdown("---\n### RUNTIME\nGroq · Gemini · yFinance · nba_api · Supabase")

# ════════════════════════════════════════
#  NEW ANALYSIS
# ════════════════════════════════════════
if page == "NEW ANALYSIS":
    # ─── HEADER ───
    mode = st.session_state.mode
    H(f'<div class="header-bar"><div class="header-logo">PARALLAX <span>v{APP_VERSION}</span></div>'
      '<div class="header-status"><span class="live-dot"></span>LIVE FEED · GROQ × GEMINI</div></div>')
    selected_mode = st.radio(
        "mode_toggle", ["equities", "sports"],
        index=0 if mode == "equities" else 1,
        horizontal=True, label_visibility="collapsed",
        key="mode_radio"
    )
    if selected_mode != mode:
        st.session_state.mode = selected_mode
        st.rerun()
    mode = st.session_state.mode

    H('<div style="border-bottom:1px solid #27272a;margin-bottom:1rem"></div>')

    # ─── SUGGESTION CHIPS ───
    if mode == "equities":
        EXAMPLES = {"Analyze NVDA": "Analyze Nvidia's current position and outlook",
                    "TSLA outlook": "What's the bull vs bear case for Tesla?",
                    "AAPL earnings": "Break down Apple's earnings potential"}
        placeholder = "Initialize debate: e.g., Analyze NVDA before earnings..."
    else:
        EXAMPLES = {"Lakers analysis": "Analyze the Lakers' current form and win probability",
                    "Celtics chances": "What are the Celtics' chances in their next game?",
                    "Thunder outlook": "Break down the Thunder's playoff outlook"}
        placeholder = "Initialize debate: e.g., Analyze the Lakers' chances..."

    def _set(q): st.session_state["query_input"]=q; st.session_state["auto_run"]=True
    cols = st.columns(len(EXAMPLES))
    for i,(l,q) in enumerate(EXAMPLES.items()):
        with cols[i]: st.button(l, key=f"ex_{i}", width="stretch", on_click=_set, args=(q,), type="secondary")

    # ─── TERMINAL INPUT ───
    user_query = st.text_input("query", key="query_input", label_visibility="collapsed",
                               placeholder=placeholder)

    # ─── DEPTH MODE TOGGLE ───
    # Kronos (neural forecast) is equities-only — it's a candlestick model.
    depth_options = ["regular", "deep", "kronos"] if mode == "equities" else ["regular", "deep"]
    saved_depth = st.session_state.depth_mode
    if saved_depth not in depth_options:
        saved_depth = "regular"
    DEPTH_LABELS = {"regular": "⚡ Regular", "deep": "🔬 Deep Dive", "kronos": "🔮 Kronos"}
    depth_col1, depth_col2 = st.columns([6.5, 3.5])
    with depth_col1:
        depth_mode = st.radio(
            "analysis_depth", depth_options,
            index=depth_options.index(saved_depth),
            horizontal=True, label_visibility="collapsed",
            key="depth_radio",
            format_func=lambda x: DEPTH_LABELS.get(x, x)
        )
        st.session_state.depth_mode = depth_mode
    with depth_col2:
        DEPTH_BADGES = {
            "regular": ("regular", "FAST · 2-SENTENCE ROUNDS"),
            "deep": ("deep", "COMPREHENSIVE · MULTI-PARAGRAPH"),
            "kronos": ("kronos", "NEURAL · KRONOS FORECAST MODEL"),
        }
        badge_cls, badge_txt = DEPTH_BADGES.get(depth_mode, DEPTH_BADGES["regular"])
        H(f'<div class="depth-toggle-row"><span class="depth-badge {badge_cls}">{badge_txt}</span></div>')

    run_clicked = st.button("INITIALIZE DEBATE  →", width="stretch", key="analyze_btn", type="primary")
    auto_run = st.session_state.pop("auto_run", False)
    should_run = (run_clicked or auto_run) and user_query

    if should_run:
        H('<hr class="divider">')
        s1 = st.empty()
        s1.markdown(step_html("run", "Classifying query…"), unsafe_allow_html=True)
        time.sleep(0.3)
        route = route_query(user_query)
        domain, subject = route["domain"], route["subject"]
        s1.markdown(step_html("done", f"Classified as <b>{html.escape(domain.upper())}</b> — subject: <b>{html.escape(str(subject))}</b>"), unsafe_allow_html=True)

        # ════════ STOCKS ════════
        if domain == "stocks":
            s2 = st.empty()
            s2.markdown(step_html("run", "Resolving ticker…"), unsafe_allow_html=True)
            ticker = cached_ticker(subject)
            s2.markdown(step_html("done", f"Ticker: <b>{html.escape(str(ticker))}</b>"), unsafe_allow_html=True)

            s3 = st.empty()
            use_kronos = st.session_state.depth_mode == "kronos"
            fetch_msg = (f"Fetching data + running Kronos neural forecast for {ticker}…"
                         if use_kronos else f"Fetching data for {ticker}…")
            s3.markdown(step_html("run", fetch_msg), unsafe_allow_html=True)
            try:
                ctx = dict(fetch_stocks_ctx(ticker, "kronos" if use_kronos else "quant"))
            except Exception as e:
                s3.markdown(step_html("done", "Failed"), unsafe_allow_html=True)
                H(err_html(e))
                auto_scroll(); st.stop()
            # Apply the market-wide regime to the signal (kept out of the cached,
            # per-ticker context since the regime is shared across tickers).
            regime = cached_regime()
            ctx["regime"] = regime
            ctx["signal"] = compute_stock_signal(ctx["technicals"], ctx["catalysts"],
                                                 ticker=ctx["ticker"], regime=regime)
            loaded_msg = "Data loaded · Kronos forecast ready" if ctx.get("kronos") else "Data loaded"
            s3.markdown(step_html("done", loaded_msg), unsafe_allow_html=True)
            if ctx.get("kronos_error"):
                H(f'<div class="warn-card">[!!] Kronos forecast unavailable — using quant projections. ({html.escape(str(ctx["kronos_error"]))})</div>')
            _k = ctx.get("kronos")
            if _k and not _k.get("reliable", True) and _k.get("warning"):
                H(f'<div class="warn-card">[!!] {html.escape(_k["warning"])}</div>')

            col_main, col_side = st.columns([7, 3])

            with col_main:
                render_stocks_chart(ctx)

                H('<div class="debate-live-panel"><div class="side-section-title">INDEPENDENT ANALYSES</div>')
                ds = ctx["data_summary"] + ctx["vol_summary"]
                name = ctx["name"]
                dm = depth_mode  # "regular" or "deep"
                tech = ctx.get("technicals", {})

                # Inject computed technicals into the data block the debaters see
                tech_line = (f"\nTechnical Indicators (computed):\n"
                             f"  RSI-14: {tech.get('rsi_14', 'N/A')}\n"
                             f"  Momentum Score: {tech.get('alpha_factors', {}).get('momentum', 'N/A')}/100\n"
                             f"  Valuation Score: {tech.get('alpha_factors', {}).get('valuation', 'N/A')}/100\n"
                             f"  Annualized Volatility: {tech.get('annualized_vol', 'N/A')}%\n"
                             f"  GBM Projections: 1D={tech.get('projections', {}).get('one_day', 'N/A')} "
                             f"1W={tech.get('projections', {}).get('one_week', 'N/A')} "
                             f"1M={tech.get('projections', {}).get('one_month', 'N/A')} "
                             f"1Y={tech.get('projections', {}).get('one_year', 'N/A')}")
                ds += tech_line
                catalysts = ctx.get("catalysts", {})
                ds += f"\n\nCatalyst / News Context:\n{catalysts.get('summary', 'No catalyst context available.')}"
                ds += (f"\n\nMacro & Sentiment Backdrop:\n  {regime.get('summary', 'Market regime unavailable.')}"
                       f"\n  News sentiment: {catalysts.get('sentiment', 0):+d}/100 — {catalysts.get('sentiment_rationale', 'n/a')}")

                if dm == "deep":
                    analyst_instr = (f'Provide a comprehensive 2-to-3 paragraph independent analysis. '
                                f'Structure: (1) open with your thesis, (2) cite at least 4 specific data points from above '
                                f'(price, P/E, RSI, 52-week range, market cap, 30-day change, volatility, sector), '
                                f'(3) close with your conviction level. Do not mention or anticipate another analyst.')
                else:
                    analyst_instr = (f'Give a 2-sentence independent argument. '
                                f'You MUST cite at least 2 specific numbers from the data above (including RSI or volatility). '
                                f'No vague claims — every sentence must reference a concrete figure. Only output your analysis.')

                slot1 = st.empty()
                slot1.markdown(typing_html("Bull"), unsafe_allow_html=True)
                bull_r1 = call_debate_agent(
                    f'You are The Bull — a senior growth analyst bullish on {name}.\n'
                    f'LIVE DATA:\n{ds}\n\n'
                    f'Rules: Independently analyze why {name} may be a BUY right now. {analyst_instr}',
                    "🟢 Bull", depth_mode=dm)
                slot1.markdown(debate_msg("BULL","Independent Analysis",bull_r1.strip()), unsafe_allow_html=True)

                slot2 = st.empty()
                slot2.markdown(typing_html("Bear"), unsafe_allow_html=True)
                bear_r1 = call_debate_agent(
                    f'You are The Bear — a senior risk analyst skeptical of {name}.\n'
                    f'LIVE DATA:\n{ds}\n\n'
                    f'Rules: Independently analyze why {name} may be SOLD or AVOIDED. {analyst_instr}',
                    "🔴 Bear", depth_mode=dm)
                slot2.markdown(debate_msg("BEAR","Independent Analysis",bear_r1.strip()), unsafe_allow_html=True)

                slot5 = st.empty()
                slot5.markdown(typing_html("Judge"), unsafe_allow_html=True)
                result = run_stocks_judge(ctx, user_query,
                    bull_args=[bull_r1.strip()],
                    bear_args=[bear_r1.strip()])
                slot5.markdown(debate_msg("JUDGE","Final Ruling",result["summary"]), unsafe_allow_html=True)
                H('</div>')

            with col_side:
                render_stocks_sidebar(ctx, result)

            analysis = {"domain":"stocks","subject":ticker,"query":user_query,
                        "ctx":ctx,"bull":bull_r1.strip(),"bear":bear_r1.strip(),"result":result}
            st.session_state.last_analysis = analysis
            st.session_state.history = (st.session_state.history + [analysis])[-12:]
            render_share_section(analysis)

        # ════════ NBA ════════
        elif domain == "sports":
            s2 = st.empty()
            s2.markdown(step_html("run", f"Fetching NBA data for {subject}…"), unsafe_allow_html=True)
            try:
                ctx = fetch_nba_ctx(subject)
            except Exception as e:
                s2.markdown(step_html("done", "Failed"), unsafe_allow_html=True)
                H(err_html(e))
                auto_scroll(); st.stop()
            s2.markdown(step_html("done", f"Data loaded for <b>{html.escape(str(ctx['team_name']))}</b>"), unsafe_allow_html=True)
            if ctx.get("data_quality", "ok") != "ok" and ctx.get("data_note"):
                H(f'<div class="warn-card">[!!] {html.escape(ctx["data_note"])}</div>')

            team_name = ctx["team_name"]
            col_main, col_side = st.columns([7, 3])

            with col_main:
                render_nba_chart(ctx)

                H('<div class="debate-live-panel"><div class="side-section-title">INDEPENDENT ANALYSES</div>')
                ds = ctx["data_summary"]
                dm = depth_mode
                catalysts = ctx.get("catalysts", {})
                ds += f"\n\nCatalyst / News Context:\n{catalysts.get('summary', 'No catalyst context available.')}"

                if dm == "deep":
                    analyst_instr = (f'Provide a comprehensive 2-to-3 paragraph independent analysis. '
                                f'Structure: (1) open with your thesis, (2) cite at least 4 specific stats from above '
                                f'(point totals, W/L record, FG%, specific game scores, standings, point differentials), '
                                f'(3) discuss matchup or schedule factors. Do not mention or anticipate another analyst.')
                else:
                    analyst_instr = (f'Give a 2-sentence independent argument. '
                                f'You MUST cite at least 2 specific stats from the data. '
                                f'No vague claims — every sentence must reference a concrete number. Only output your analysis.')

                slot1 = st.empty()
                slot1.markdown(typing_html("Bull"), unsafe_allow_html=True)
                bull_r1 = call_debate_agent(
                    f'You are The Bull — an NBA analyst optimistic about {team_name}.\n'
                    f'LIVE DATA:\n{ds}\n\n'
                    f'Rules: Independently analyze why {team_name} may WIN their next game. {analyst_instr}',
                    "🟢 Bull", depth_mode=dm)
                slot1.markdown(debate_msg("BULL","Independent Analysis",bull_r1.strip()), unsafe_allow_html=True)

                slot2 = st.empty()
                slot2.markdown(typing_html("Bear"), unsafe_allow_html=True)
                bear_r1 = call_debate_agent(
                    f'You are The Bear — an NBA analyst skeptical of {team_name}.\n'
                    f'LIVE DATA:\n{ds}\n\n'
                    f'Rules: Independently analyze why {team_name} may LOSE their next game. {analyst_instr}',
                    "🔴 Bear", depth_mode=dm)
                slot2.markdown(debate_msg("BEAR","Independent Analysis",bear_r1.strip()), unsafe_allow_html=True)

                slot5 = st.empty()
                slot5.markdown(typing_html("Judge"), unsafe_allow_html=True)
                result = run_nba_judge(ctx, user_query, [bull_r1.strip()], [bear_r1.strip()])
                slot5.markdown(debate_msg("JUDGE","Final Ruling",result["summary"]), unsafe_allow_html=True)
                H('</div>')

            with col_side:
                render_nba_sidebar(ctx, result)

            analysis = {"domain":"sports","subject":team_name,"query":user_query,
                        "ctx":ctx,"bull":bull_r1.strip(),"bear":bear_r1.strip(),"result":result}
            st.session_state.last_analysis = analysis
            st.session_state.history = (st.session_state.history + [analysis])[-12:]
            render_share_section(analysis)

        # ════════ OUT OF SCOPE ════════
        elif domain == "out_of_scope":
            s1.markdown(step_html("done",'<b>OUT OF SCOPE</b>'), unsafe_allow_html=True)
            H("""<div class="scope-card"><div class="scope-title">Outside Operational Scope</div>
                <div class="scope-body">This terminal covers <b>Financial Markets</b> and <b>NBA Analytics</b> only.</div>
                <div class="scope-tags"><span class="scope-tag">[STK] Equities</span><span class="scope-tag">[NBA] Basketball</span></div></div>""")
        else:
            H('<div class="err-card">[ERR] Unexpected routing error.</div>')
        auto_scroll()

    else:
        if run_clicked and not user_query:
            H('<div class="warn-card">[!!] Empty query — pick an example above or type your own.</div>')
        if st.session_state.get("last_analysis"):
            render_saved_analysis(st.session_state.last_analysis)

    # Deferred so a just-run analysis shows in the log on the same rerun.
    if query_log_slot is not None:
        render_query_log(query_log_slot)

# ════════════════════════════════════════
#  WATCHLIST
# ════════════════════════════════════════
elif page == "WATCHLIST":
    H('<div class="lb-hero"><div class="hero-badge">SAVED</div>'
      '<div class="lb-hero-title">WATCHLIST</div>'
      '<div class="lb-hero-sub">Your tracked names — one click to re-analyze.</div></div>')
    wl = load_watchlist()
    if not wl:
        H('<div class="lb-empty"><div class="lb-empty-title">Watchlist is empty</div>'
          '<div class="lb-empty-body">Add a name from any analysis with ☆ Add to watchlist.</div></div>')
    else:
        def _analyze_wl(e):
            st.session_state["query_input"] = e.get("query") or f"Analyze {e['label']}"
            st.session_state["auto_run"] = True
            st.session_state["nav"] = "NEW ANALYSIS"
        def _remove_wl(e):
            save_watchlist(toggle_watchlist(load_watchlist(), e))
        for i, e in enumerate(reversed(wl)):
            tag = "STK" if e["domain"] == "stocks" else "NBA"
            c1, c2, c3 = st.columns([6, 2, 2])
            with c1:
                H(f'<div class="proj-row"><span class="proj-label">[{tag}]</span> '
                  f'<b style="color:#fafafa">{html.escape(str(e.get("label", e["subject"])))}</b> '
                  f'<span style="color:#52525b;font-size:0.7rem">· added {html.escape(str(e.get("added","")))}</span></div>')
            with c2:
                st.button("Analyze", key=f"wla_{i}", on_click=_analyze_wl, args=(e,),
                          type="primary", width="stretch")
            with c3:
                st.button("Remove", key=f"wlr_{i}", on_click=_remove_wl, args=(e,),
                          type="secondary", width="stretch")

# ════════════════════════════════════════
#  LEADERBOARD
# ════════════════════════════════════════
elif page == "LEADERBOARD":
    H("""<div class="lb-hero"><div class="hero-badge">AGENTIC TRUTH LOOP</div>
        <div class="lb-hero-title">ACCURACY//LEADERBOARD</div>
        <div class="lb-hero-sub">How often is the terminal actually right?</div></div>""")
    graded_rows, all_rows = [], []
    if supabase_client:
        try:
            graded_rows = (supabase_client.table("predictions").select("*").not_.is_("actual_result","null").order("created_at",desc=True).execute()).data or []
            all_rows = (supabase_client.table("predictions").select("id,actual_result").execute()).data or []
        except Exception as e:
            H(err_html(f"Could not reach the prediction database — Supabase may be paused or offline. Detail: {e}"))
    pending = sum(1 for r in all_rows if r.get("actual_result") is None)
    if not graded_rows:
        H(f'<div class="lb-empty"><div class="lb-empty-title">No Graded Predictions</div><div class="lb-empty-body">Run <code>python grader.py</code>. {pending} pending.</div></div>')
    else:
        from grader import brier_score, reliability_buckets  # safe: Supabase is configured here
        total=len(graded_rows); wins=sum(1 for r in graded_rows if r["actual_result"] is True); losses=total-wins
        acc=(wins/total*100) if total>0 else 0
        H(f'<div class="lb-acc-card"><div class="lb-acc-label">Agent Accuracy</div><div class="lb-acc-value">{acc:.1f}%</div><div class="lb-acc-sub">{wins}/{total} correct</div></div>')
        c1,c2,c3=st.columns(3)
        with c1: H(f'<div class="lb-stat-card"><div class="lb-stat-num">{total}</div><div class="lb-stat-label">Graded</div></div>')
        with c2: H(f'<div class="lb-stat-card"><div class="lb-stat-num wins">{wins}</div><div class="lb-stat-label">Hits</div></div>')
        with c3: H(f'<div class="lb-stat-card"><div class="lb-stat-num losses">{losses}</div><div class="lb-stat-label">Misses</div></div>')

        # ── Per-domain accuracy + Brier score ──
        def _acc(rs):
            n=len(rs); w=sum(1 for r in rs if r["actual_result"] is True)
            return (w/n*100, n) if n else (None, 0)
        stk_acc, stk_n = _acc([r for r in graded_rows if r["domain"]=="stocks"])
        nba_acc, nba_n = _acc([r for r in graded_rows if r["domain"]=="sports"])
        brier = brier_score(graded_rows)
        H('<div class="lb-section-title">Breakdown</div>')
        if stk_n:
            H(f'<div class="proj-row"><span class="proj-label">[STK] Stocks</span>'
              f'<span style="color:#a1a1aa;font-weight:600">{stk_acc:.0f}% · {stk_n} graded</span></div>')
        if nba_n:
            H(f'<div class="proj-row"><span class="proj-label">[NBA] Basketball</span>'
              f'<span style="color:#a1a1aa;font-weight:600">{nba_acc:.0f}% · {nba_n} graded</span></div>')
        if brier is not None:
            bcolor = "#22c55e" if brier < 0.2 else "#f59e0b" if brier < 0.25 else "#ef4444"
            H(f'<div class="proj-row"><span class="proj-label">Brier Score '
              f'<span style="font-size:0.6rem;color:#52525b">(lower better · 0.25 = no skill)</span></span>'
              f'<span style="color:{bcolor};font-weight:700">{brier:.3f}</span></div>')

        # ── Calibration: does stated confidence match reality? ──
        buckets = reliability_buckets(graded_rows)
        if total >= 10 and buckets:
            H('<div class="side-section-title">CALIBRATION <span style="font-size:0.55rem;color:#52525b">(stated confidence vs actual hit-rate)</span></div>')
            for b in buckets:
                render_alpha_bar(f'Says {b["avg_conf"]:.0f}% ({b["label"]}, n={b["n"]})', int(round(b["hit_rate"])))
        else:
            H('<div class="proj-row"><span class="proj-label" style="font-size:0.72rem">'
              'Calibration unlocks at 10+ graded predictions.</span></div>')

        H('<div class="lb-section-title">Recent Predictions</div>')
        th='<table class="lb-table"><thead><tr><th>Date</th><th>Domain</th><th>Target</th><th>Verdict</th><th>Result</th></tr></thead><tbody>'
        for r in graded_rows[:10]:
            try: ds=datetime.fromisoformat(r["created_at"]).strftime("%b %d")
            except Exception: ds=str(r.get("created_at",""))[:10]
            w=r["actual_result"] is True; bc="win" if w else "loss"; bt="▲ HIT" if w else "▼ MISS"
            tg="STK" if r["domain"]=="stocks" else "NBA"
            target=html.escape(str(r.get("target","")))
            verdict=html.escape(str(r.get("llm_verdict","")))
            th+=f'<tr><td>{html.escape(ds)}</td><td>[{tg}]</td><td><b>{target}</b></td><td>{verdict}</td><td><span class="lb-badge {bc}">{bt}</span></td></tr>'
        th+="</tbody></table>"; H(th)

H(f'<div class="app-ft">PARALLAX V{APP_VERSION} • INDEPENDENT AI ANALYSTS • SUPABASE BACKEND</div>')
