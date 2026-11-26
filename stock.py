"""Stock details page: price charts, history, 52-week range, financials, ownership, analysts, events,
news, peers and the dashboard's own signals for one NSE stock.

Educational tool only. Not investment advice.
"""
from datetime import date, datetime, timedelta
from urllib.parse import quote, quote_plus

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from plotly.subplots import make_subplots

from common import fetch_fundamentals, fetch_prices
from universes import DEFAULT_UNIVERSE, all_nse, universe
from scoring import VERDICT_COLORS, evaluate, sector_pe_medians
from signals import COLORS, add_indicators, score_row, signal
from views import CLICK_HINT, open_details_on_select

PERIODS = {  # label: (yfinance period, interval)
    "1D": ("1d", "5m"), "5D": ("5d", "15m"), "1M": ("1mo", "1d"), "6M": ("6mo", "1d"),
    "1Y": ("1y", "1d"), "5Y": ("5y", "1wk"), "Max": ("max", "1mo"),
}


# ---------------------------------------------------------------- data
def _ticker(symbol: str) -> yf.Ticker:
    return yf.Ticker(f"{symbol}.NS")


@st.cache_data(ttl=900, show_spinner=False)
def get_info(symbol: str) -> dict:
    try:
        return _ticker(symbol).info or {}
    except Exception:
        return {}


@st.cache_data(ttl=900, show_spinner=False)
def get_history(symbol: str, period: str, interval: str) -> pd.DataFrame:
    try:
        df = _ticker(symbol).history(period=period, interval=interval, auto_adjust=True)
    except Exception:
        return pd.DataFrame()
    if not df.empty and df.index.tz is not None:
        df.index = df.index.tz_convert("Asia/Kolkata")
    return df.dropna(subset=["Close"])


@st.cache_data(ttl=900, show_spinner=False)
def get_nifty() -> pd.Series | None:
    try:
        s = yf.Ticker("^NSEI").history(period="5y", interval="1d", auto_adjust=True).Close
    except Exception:
        return None
    s.index = s.index.tz_convert("Asia/Kolkata")
    return s if len(s) else None


@st.cache_data(ttl=86400, show_spinner=False)
def get_statements(symbol: str) -> dict[str, pd.DataFrame]:
    t, out = _ticker(symbol), {}
    for name in ["income_stmt", "quarterly_income_stmt", "balance_sheet", "cashflow"]:
        try:
            out[name] = getattr(t, name)
        except Exception:
            out[name] = pd.DataFrame()
    return out


@st.cache_data(ttl=3600, show_spinner=False)
def get_extras(symbol: str) -> dict:
    t, out = _ticker(symbol), {}
    for name in ["calendar", "recommendations", "dividends", "splits"]:
        try:
            out[name] = getattr(t, name)
        except Exception:
            out[name] = None
    return out


@st.cache_data(ttl=900, show_spinner=False)
def get_news(symbol: str) -> list[dict] | None:
    try:
        items = _ticker(symbol).news or []
    except Exception:
        return None
    out = []
    for it in items[:15]:
        c = it.get("content", it)
        url = ((c.get("canonicalUrl") or {}).get("url") or (c.get("clickThroughUrl") or {}).get("url")
               or c.get("link"))
        title = (c.get("title") or "").replace("[", "(").replace("]", ")")
        if title and url and str(url).startswith("http"):
            out.append(dict(title=title, url=url, summary=c.get("summary") or "",
                            source=(c.get("provider") or {}).get("displayName") or c.get("publisher") or "",
                            when=c.get("pubDate") or c.get("providerPublishTime")))
    return out


# ---------------------------------------------------------------- formatting
def isnum(x) -> bool:
    return x is not None and not (isinstance(x, float) and np.isnan(x))


def inr(x, d=2):
    return f"₹{x:,.{d}f}" if isnum(x) else "—"


def crore(x):
    if not isnum(x):
        return "—"
    cr = x / 1e7
    return f"₹{cr / 1e5:,.2f} lakh Cr" if abs(cr) >= 1e5 else f"₹{cr:,.0f} Cr"


def pct(x, mult=100, d=1, sign=False):
    if not isnum(x):
        return "—"
    return f"{x * mult:+.{d}f}%" if sign else f"{x * mult:.{d}f}%"


def pick(df: pd.DataFrame, names: list[str]) -> pd.Series | None:
    for n in names:
        if df is not None and not df.empty and n in df.index:
            return df.loc[n]
    return None


def price_on_or_before(s: pd.Series, when) -> float | None:
    s = s[s.index <= when]
    return s.iloc[-1] if len(s) else None


def period_return(s: pd.Series, delta: timedelta, annualise_years: float | None = None):
    start = price_on_or_before(s, s.index[-1] - delta)
    if not start:
        return None
    r = s.iloc[-1] / start - 1
    return (1 + r) ** (1 / annualise_years) - 1 if annualise_years else r


# ---------------------------------------------------------------- choose stock
stocks = all_nse()
names = dict(zip(stocks.symbol, stocks.name))
choices = stocks.symbol.tolist()
current = st.session_state.get("detail_symbol", "RELIANCE")
if current not in names:
    choices = [current] + choices


def _picked():
    st.session_state["detail_symbol"] = st.session_state["sd_pick"]


st.session_state["sd_pick"] = current  # keeps the box in step when arriving from a table click
sym = st.selectbox(f"Search all {len(stocks):,} NSE stocks by name or symbol", choices, key="sd_pick",
                   on_change=_picked, format_func=lambda s: f"{s} · {names.get(s, '')}")

with st.spinner(f"Loading {sym}…"):
    info = get_info(sym)
    daily5 = get_history(sym, "5y", "1d")
if daily5.empty:
    st.error(f"No price data for **{sym}** on NSE. Check the symbol (e.g. `TCS`, `M&M`, `BAJAJ-AUTO`).")
    st.stop()

close = daily5.Close
ltp = info.get("currentPrice") or info.get("regularMarketPrice") or close.iloc[-1]
prev = info.get("previousClose") or (close.iloc[-2] if len(close) > 1 else ltp)
year = daily5[daily5.index >= daily5.index[-1] - timedelta(days=365)]
hi52 = info.get("fiftyTwoWeekHigh") or year.High.max()
lo52 = info.get("fiftyTwoWeekLow") or year.Low.min()
name = info.get("longName") or info.get("shortName") or sym

# ---------------------------------------------------------------- header
st.title(name)
st.caption(" · ".join(x for x in [f"NSE: {sym}", info.get("sector"), info.get("industry")] if x)
           + " · Prices ~15 min delayed · Educational tool, not investment advice")

m = st.columns(3) + st.columns(3)
m[0].metric("Last price", inr(ltp), f"{ltp - prev:+,.2f} ({(ltp / prev - 1) * 100:+.2f}%)")
m[1].metric("Day range", f"{inr(info.get('dayLow'), 0)} – {inr(info.get('dayHigh'), 0)}")
m[2].metric("Market cap", crore(info.get("marketCap")))
m[3].metric("P/E (TTM)", f"{info['trailingPE']:.1f}" if isnum(info.get("trailingPE")) else "—")
m[4].metric("Dividend yield", f"{info['dividendYield']:.2f}%" if isnum(info.get("dividendYield")) else "—")
m[5].metric("Volume", f"{int(daily5.Volume.iloc[-1]):,}",
            f"{daily5.Volume.iloc[-1] / info['averageVolume']:.1f}× avg" if info.get("averageVolume") else None,
            delta_color="off")

# 52-week range bar
pos = (ltp - lo52) / (hi52 - lo52) if hi52 and lo52 and hi52 > lo52 else 0.5
st.markdown(f"**52-week range** · Low {inr(lo52)} &nbsp;→&nbsp; High {inr(hi52)} · "
            f"{(ltp / hi52 - 1) * 100:+.1f}% from high, {(ltp / lo52 - 1) * 100:+.1f}% from low")
st.progress(min(max(pos, 0.0), 1.0))

# ---------------------------------------------------------------- dashboard signals + decision snapshot
funds_all = fetch_fundamentals(tuple(universe(DEFAULT_UNIVERSE)))
sector_pe, overall_pe = sector_pe_medians(funds_all)
weekly = fetch_prices((sym,), period="10y", interval="1wk", min_rows=60).get(sym)
lt = evaluate(info, weekly, sector_pe.get(info.get("sector"), overall_pe)) if weekly is not None else None
dly = fetch_prices((sym,)).get(sym)
sw_sig = sw_pts = None
if dly is not None:
    dly = add_indicators(dly)
    sw_sig = signal(dly, len(dly) - 1)
    sw_pts, _ = score_row(dly, len(dly) - 1)

good, watch = [], []
if lt:
    for c in lt["checks"]:
        if c["_e"] == c["_m"]:
            good.append(f"{c['Metric']}: {c['Value']}")
        elif c["_e"] == 0:
            watch.append(f"{c['Metric']}: {c['Value']}")
if pos >= 0.95:
    watch.append("Trading near its 52-week high: strong momentum, but not a cheap entry")
elif pos <= 0.10:
    watch.append("Near its 52-week low: find out why before buying")
tgt, n_an = info.get("targetMeanPrice"), info.get("numberOfAnalystOpinions")
if isnum(tgt) and n_an:
    up = tgt / ltp - 1
    (good if up > 0.15 else watch if up < 0 else good if up > 0.05 else watch).append(
        f"Average analyst target {inr(tgt, 0)} ({up * 100:+.0f}%, {n_an} analysts)")
ins = info.get("heldPercentInsiders")
if isnum(ins) and ins >= 0.5:  # low isn't a red flag: many quality firms (e.g. HDFC Bank) have no promoter
    good.append(f"Promoter / insider holding {pct(ins)}")
beta = info.get("beta")
if isnum(beta) and beta > 1.3:
    watch.append(f"Beta {beta:.2f}: moves more than the market")
ex = get_extras(sym)
cal = ex.get("calendar") if isinstance(ex.get("calendar"), dict) else {}
earn = cal.get("Earnings Date") or []
earn = earn[0] if isinstance(earn, list) and earn else earn if isinstance(earn, date) else None
if earn and 0 <= (earn - date.today()).days <= 14:
    watch.append(f"Results due {earn:%d %b}: the price may swing")

s1, s2, s3 = st.columns([1, 1, 2])
if lt:
    s1.markdown(f"**Long-term view**<br><span style='color:{VERDICT_COLORS[lt['verdict']]};font-size:1.25rem;"
                f"font-weight:700'>{lt['verdict']}</span><br>Quality score {lt['score']}/100 · "
                f"accumulate below {inr(lt['buy_below'], 0)}", unsafe_allow_html=True)
if sw_sig:
    s2.markdown(f"**Swing-trading view**<br><span style='color:{COLORS[sw_sig]};font-size:1.25rem;"
                f"font-weight:700'>{sw_sig}</span><br>Technical score {sw_pts}/7", unsafe_allow_html=True)
with s3.container(border=True):
    g, w = st.columns(2)
    g.markdown("**👍 Looks good**\n" + ("".join(f"\n- {x}" for x in good[:6]) or "\n- —"))
    w.markdown("**⚠️ Watch out**\n" + ("".join(f"\n- {x}" for x in watch[:6]) or "\n- —"))

# ---------------------------------------------------------------- tabs
tabs = st.tabs(["📈 Chart", "📊 Returns & history", "🧾 Financials", "🏛 Ownership & analysts",
                "📅 Dividends & events", "📰 News", "👥 Peers", "ℹ️ About"])

with tabs[0]:
    c1, c2, c3 = st.columns([3, 1, 1])
    label = c1.segmented_control("Period", list(PERIODS), default="1Y", key="sd_period") or "1Y"
    kind = c2.segmented_control("Type", ["Candles", "Line"], default="Candles", key="sd_kind") or "Candles"
    show_ma = c3.toggle("50/200-day averages", value=True, key="sd_ma")
    period, interval = PERIODS[label]
    if interval == "1d":  # load extra history so the moving averages exist from the first visible day
        base = daily5.copy()
        base["MA50"], base["MA200"] = base.Close.rolling(50).mean(), base.Close.rolling(200).mean()
        days = {"1mo": 31, "6mo": 183, "1y": 366}[period]
        h = base[base.index >= base.index[-1] - timedelta(days=days)]
    else:
        h = get_history(sym, period, interval)
    if h.empty:
        st.info("No chart data for this period.")
    else:
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.78, 0.22], vertical_spacing=0.03)
        if kind == "Candles":
            fig.add_trace(go.Candlestick(x=h.index, open=h.Open, high=h.High, low=h.Low, close=h.Close,
                                         name=sym), 1, 1)
        else:
            fig.add_trace(go.Scatter(x=h.index, y=h.Close, name=sym, line=dict(color="#0969da", width=1.8),
                                     fill="tozeroy", fillcolor="rgba(9,105,218,0.06)"), 1, 1)
            fig.update_yaxes(range=[h.Low.min() * 0.97, h.High.max() * 1.02], row=1, col=1)
        if show_ma and "MA50" in h:
            fig.add_trace(go.Scatter(x=h.index, y=h.MA50, name="50-day avg", line=dict(color="#bf8700", width=1.2)), 1, 1)
            fig.add_trace(go.Scatter(x=h.index, y=h.MA200, name="200-day avg", line=dict(color="#8250df", width=1.2)), 1, 1)
        if label in ("6M", "1Y"):
            fig.add_hline(y=hi52, line_dash="dot", line_color="#1a7f37", annotation_text="52W high", row=1, col=1)
            fig.add_hline(y=lo52, line_dash="dot", line_color="#cf222e", annotation_text="52W low", row=1, col=1)
        up = (h.Close >= h.Open).to_numpy()
        fig.add_trace(go.Bar(x=h.index, y=h.Volume, name="Volume", showlegend=False,
                             marker_color=np.where(up, "rgba(26,127,55,0.5)", "rgba(207,34,46,0.5)")), 2, 1)
        breaks = [dict(bounds=["sat", "mon"])]
        if interval in ("5m", "15m"):
            breaks.append(dict(bounds=[15.5, 9.25], pattern="hour"))
        if interval not in ("1wk", "1mo"):
            fig.update_xaxes(rangebreaks=breaks)
        fig.update_layout(height=560, xaxis_rangeslider_visible=False, margin=dict(t=10, b=10),
                          legend=dict(orientation="h", y=1.04), yaxis_title="₹")
        st.plotly_chart(fig, width="stretch")
        chg = h.Close.iloc[-1] / h.Close.iloc[0] - 1
        st.caption(f"{label} change: {chg * 100:+.2f}% · High {inr(h.High.max())} · Low {inr(h.Low.min())}")

with tabs[1]:
    nifty = get_nifty()
    spans = [("1 week", timedelta(days=7), None), ("1 month", timedelta(days=30), None),
             ("3 months", timedelta(days=91), None), ("6 months", timedelta(days=182), None),
             ("1 year", timedelta(days=365), None), ("3 years (CAGR)", timedelta(days=3 * 365), 3),
             ("5 years (CAGR)", timedelta(days=5 * 365 - 5), 5)]
    rows = []
    for lab, delta, yrs in spans:
        r = period_return(close, delta, yrs)
        n = period_return(nifty, delta, yrs) if nifty is not None else None
        rows.append({"Period": lab, sym: r, "Nifty 50": n,
                     "Beat Nifty?": None if r is None or n is None else ("✅ Yes" if r > n else "❌ No")})
    ytd_start = price_on_or_before(close, pd.Timestamp(date.today().year - 1, 12, 31, tz=close.index.tz))
    if ytd_start:
        rows.insert(4, {"Period": "Year to date", sym: close.iloc[-1] / ytd_start - 1, "Nifty 50": None,
                        "Beat Nifty?": None})
    rt = pd.DataFrame(rows)
    st.dataframe(rt.style.format({sym: lambda v: pct(v, sign=True), "Nifty 50": lambda v: pct(v, sign=True)},
                                 na_rep="—"), hide_index=True, width="stretch")

    monthly = get_history(sym, "max", "1mo")
    if not monthly.empty:
        yearly = monthly.Close.groupby(monthly.index.year).last().pct_change().dropna() * 100
        yearly = yearly.iloc[-12:]
        fig = go.Figure(go.Bar(x=yearly.index.astype(str), y=yearly.values,
                               marker_color=np.where(yearly.values >= 0, "#1a7f37", "#cf222e"),
                               text=[f"{v:+.0f}%" for v in yearly.values], textposition="outside"))
        fig.update_layout(title="Calendar-year returns", height=340, margin=dict(t=40, b=10), yaxis_title="%")
        st.plotly_chart(fig, width="stretch")
        st.caption(f"Listed price history on Yahoo starts {monthly.index[0]:%b %Y}. The current year is year-to-date.")

    st.markdown("**Daily price history**")
    hist = daily5.iloc[::-1][["Open", "High", "Low", "Close", "Volume"]].copy()
    hist.index = hist.index.date
    hist["Change %"] = (daily5.Close.pct_change() * 100).iloc[::-1].to_numpy()
    st.dataframe(hist.head(60).style.format({"Open": "₹{:,.2f}", "High": "₹{:,.2f}", "Low": "₹{:,.2f}",
                                             "Close": "₹{:,.2f}", "Volume": "{:,.0f}", "Change %": "{:+.2f}"}),
                 width="stretch", height=320)
    st.download_button("⬇️ Download 5 years of daily prices (CSV)", hist.to_csv().encode(),
                       file_name=f"{sym}_daily_5y.csv", mime="text/csv")

with tabs[2]:
    stm = get_statements(sym)
    inc, qinc = stm.get("income_stmt"), stm.get("quarterly_income_stmt")
    bs, cf = stm.get("balance_sheet"), stm.get("cashflow")

    def fin_chart(df, title, xfmt):
        rev = pick(df, ["Total Revenue", "Operating Revenue"])
        ni = pick(df, ["Net Income", "Net Income Common Stockholders"])
        if rev is None and ni is None:
            return False
        cols = df.columns[::-1]
        fig = go.Figure()
        if rev is not None:
            fig.add_trace(go.Bar(x=[c.strftime(xfmt) for c in cols], y=rev[cols] / 1e7, name="Revenue",
                                 marker_color="#0969da"))
        if ni is not None:
            fig.add_trace(go.Bar(x=[c.strftime(xfmt) for c in cols], y=ni[cols] / 1e7, name="Net profit",
                                 marker_color="#1a7f37"))
        fig.update_layout(title=title, barmode="group", height=330, margin=dict(t=40, b=10),
                          yaxis_title="₹ crore", legend=dict(orientation="h", y=1.12))
        st.plotly_chart(fig, width="stretch")
        return True

    f1, f2 = st.columns(2)
    with f1:
        shown = fin_chart(inc, "Yearly revenue & profit (FY ending)", "%b %Y")
    with f2:
        shown = fin_chart(qinc, "Quarterly revenue & profit", "%b %Y") or shown
    if not shown:
        st.info("Yahoo has no financial statements for this stock right now.")

    rev = pick(inc, ["Total Revenue", "Operating Revenue"])
    ni = pick(inc, ["Net Income", "Net Income Common Stockholders"])
    if rev is not None and ni is not None and len(rev.dropna()) >= 2:
        r_, n_ = rev.dropna(), ni.dropna()
        yrs = max(len(r_) - 1, 1)
        st.markdown(f"**{yrs}-year growth:** revenue {pct((r_.iloc[0] / r_.iloc[-1]) ** (1 / yrs) - 1)} a year · "
                    f"net profit {pct((n_.iloc[0] / n_.iloc[-1]) ** (1 / yrs) - 1) if n_.iloc[-1] > 0 and n_.iloc[0] > 0 else '—'} a year")

    ratios = [
        ("Return on equity (ROE)", pct(info.get("returnOnEquity")), "≥15% is good"),
        ("Return on assets (ROA)", pct(info.get("returnOnAssets")), "Banks: ≥1% is good"),
        ("Operating margin", pct(info.get("operatingMargins")), "Higher = pricing power"),
        ("Net profit margin", pct(info.get("profitMargins")), "Compare within the sector"),
        ("Revenue growth (YoY, latest qtr)", pct(info.get("revenueGrowth"), sign=True), ""),
        ("Earnings growth (YoY, latest qtr)", pct(info.get("earningsGrowth"), sign=True), ""),
        ("Debt / equity", f"{info['debtToEquity'] / 100:.2f}" if isnum(info.get("debtToEquity")) else "—",
         "<0.5 low · >1 high (not meaningful for banks)"),
        ("Current ratio", f"{info['currentRatio']:.2f}" if isnum(info.get("currentRatio")) else "—", ">1.5 comfortable"),
        ("Cash", crore(info.get("totalCash")), ""),
        ("Total debt", crore(info.get("totalDebt")), ""),
        ("Free cash flow (TTM)", crore(info.get("freeCashflow")), "Positive = self-funding"),
        ("EPS (TTM)", inr(info.get("trailingEps")), ""),
        ("Forward P/E", f"{info['forwardPE']:.1f}" if isnum(info.get("forwardPE")) else "—", "Based on next year's estimates"),
        ("Price / book", f"{info['priceToBook']:.2f}" if isnum(info.get("priceToBook")) else "—", ""),
        ("Book value / share", inr(info.get("bookValue")), ""),
        ("Dividend payout ratio", pct(info.get("payoutRatio")), "Share of profit paid as dividend"),
        ("Beta", f"{info['beta']:.2f}" if isnum(info.get("beta")) else "—", "1 = moves with the market"),
    ]
    st.markdown("**Key ratios**")
    st.dataframe(pd.DataFrame(ratios, columns=["Metric", "Value", "How to read it"]), hide_index=True,
                 width="stretch", height=38 * (len(ratios) + 1))
    st.caption("Figures are trailing twelve months from Yahoo Finance and can lag the latest results.")

with tabs[3]:
    o1, o2 = st.columns(2)
    ins, inst = info.get("heldPercentInsiders"), info.get("heldPercentInstitutions")
    with o1:
        st.markdown("**Shareholding**")
        if isnum(ins) or isnum(inst):
            ins, inst = ins or 0, inst or 0
            parts = pd.DataFrame({"Holder": ["Promoters / insiders", "Institutions (FII + DII)", "Public & others"],
                                  "Percent": [ins * 100, inst * 100, max(0, 100 - (ins + inst) * 100)]})
            fig = px.pie(parts, names="Holder", values="Percent", hole=0.55,
                         color_discrete_sequence=["#0969da", "#8250df", "#bf8700"])
            fig.update_layout(height=320, margin=dict(t=10, b=10), legend=dict(orientation="h"))
            st.plotly_chart(fig, width="stretch")
            st.caption("Yahoo's split is approximate. NSE's quarterly shareholding pattern is the official source.")
        else:
            st.info("No shareholding data from Yahoo.")
    with o2:
        st.markdown("**Analyst view**")
        if n_an:
            a = st.columns(3)
            a[0].metric("Consensus", (info.get("recommendationKey") or "—").replace("_", " ").title())
            a[1].metric("Analysts", n_an)
            a[2].metric("Avg target", inr(tgt, 0), f"{(tgt / ltp - 1) * 100:+.1f}%" if isnum(tgt) else None)
            st.markdown(f"Target range {inr(info.get('targetLowPrice'), 0)} – {inr(info.get('targetHighPrice'), 0)}")
            recs = ex.get("recommendations")
            if isinstance(recs, pd.DataFrame) and not recs.empty:
                now = recs.iloc[0]
                cats = ["strongBuy", "buy", "hold", "sell", "strongSell"]
                fig = go.Figure(go.Bar(x=[int(now.get(c, 0)) for c in cats],
                                       y=["Strong buy", "Buy", "Hold", "Sell", "Strong sell"], orientation="h",
                                       marker_color=["#116329", "#1a7f37", "#9a6700", "#cf222e", "#82071e"]))
                fig.update_layout(height=230, margin=dict(t=10, b=10), yaxis=dict(autorange="reversed"))
                st.plotly_chart(fig, width="stretch")
            st.caption("Analyst targets are opinions, often wrong, and can change after results.")
        else:
            st.info("No analyst coverage data from Yahoo.")

with tabs[4]:
    e = st.columns(3)
    e[0].metric("Next results", f"{earn:%d %b %Y}" if earn else "—")
    exd = cal.get("Ex-Dividend Date")
    e[1].metric("Last / next ex-dividend", f"{exd:%d %b %Y}" if isinstance(exd, date) else "—")
    if isnum(cal.get("Earnings Average")):
        e[2].metric("Expected EPS (next qtr)", inr(cal["Earnings Average"]))
    divs = ex.get("dividends")
    if isinstance(divs, pd.Series) and not divs.empty:
        by_year = divs.groupby(divs.index.year).sum().iloc[-10:]
        fig = go.Figure(go.Bar(x=by_year.index.astype(str), y=by_year.values, marker_color="#1a7f37",
                               text=[f"₹{v:,.1f}" for v in by_year.values], textposition="outside"))
        fig.update_layout(title="Dividend per share by year (₹)", height=320, margin=dict(t=40, b=10))
        st.plotly_chart(fig, width="stretch")
        last = divs.iloc[::-1].head(10)
        st.dataframe(pd.DataFrame({"Ex-date": last.index.date, "Dividend / share": last.values})
                     .style.format({"Dividend / share": "₹{:,.2f}"}), hide_index=True)
    else:
        st.info("No dividend history on Yahoo for this stock.")
    splits = ex.get("splits")
    if isinstance(splits, pd.Series) and not splits.empty:
        st.markdown("**Splits & bonus issues** (Yahoo shows both as splits)")
        st.dataframe(pd.DataFrame({"Date": splits.index.date, "Ratio": [f"{v:g} : 1" for v in splits.values]}),
                     hide_index=True)

with tabs[5]:
    news = get_news(sym)
    if news:
        for n in news:
            when = n["when"]
            when = (pd.to_datetime(when, unit="s" if isinstance(when, (int, float)) else None, utc=True)
                    .tz_convert("Asia/Kolkata").strftime("%d %b %Y, %I:%M %p") if when else "")
            st.markdown(f"**[{n['title']}]({n['url']})**  \n<small>{n['source']} · {when}</small>",
                        unsafe_allow_html=False)
            if n["summary"]:
                st.caption(n["summary"][:280])
    else:
        st.info("Yahoo's news feed isn't returning results right now. Use the links below for the latest coverage.")
    q = quote_plus(f"{name} share")
    l = st.columns(3)
    l[0].link_button("Google News", f"https://news.google.com/search?q={q}&hl=en-IN&gl=IN&ceid=IN:en",
                     width="stretch")
    l[1].link_button("Economic Times", f"https://economictimes.indiatimes.com/topic/{quote(name)}", width="stretch")
    l[2].link_button("NSE announcements", f"https://www.nseindia.com/get-quotes/equity?symbol={quote(sym)}",
                     width="stretch")

with tabs[6]:
    sector = info.get("sector")
    peers = [s for s, f in funds_all.items() if f.get("sector") == sector]
    if sym not in peers:
        peers = [sym] + peers
    rows = []
    for s in peers:
        f = info if s == sym else funds_all.get(s) or {}
        rows.append({"Symbol": s, "Company": f.get("longName") or s, "Market cap (₹ Cr)": (f.get("marketCap") or np.nan) / 1e7,
                     "P/E": f.get("trailingPE"), "P/B": f.get("priceToBook"),
                     "ROE %": (f.get("returnOnEquity") or np.nan) * 100,
                     "Net margin %": (f.get("profitMargins") or np.nan) * 100,
                     "Revenue growth %": (f.get("revenueGrowth") or np.nan) * 100,
                     "Div yield %": f.get("dividendYield")})
    peer_df = pd.DataFrame(rows).sort_values("Market cap (₹ Cr)", ascending=False).reset_index(drop=True)
    st.markdown(f"**{sector or 'Same-sector'} companies in the {DEFAULT_UNIVERSE}**, with {sym} highlighted. "
                f"{CLICK_HINT}")
    ev = st.dataframe(peer_df.style.format({"Market cap (₹ Cr)": "{:,.0f}", "P/E": "{:.1f}", "P/B": "{:.2f}",
                                            "ROE %": "{:.1f}", "Net margin %": "{:.1f}",
                                            "Revenue growth %": "{:+.1f}", "Div yield %": "{:.2f}"}, na_rep="—")
                      .apply(lambda r: ["background-color: rgba(9,105,218,0.12)" if r.Symbol == sym else ""] * len(r),
                             axis=1),
                      hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row",
                      key="sd_peers")
    open_details_on_select(ev, peer_df.Symbol.tolist(), "sd_peers")

with tabs[7]:
    if info.get("longBusinessSummary"):
        st.write(info["longBusinessSummary"])
    a = st.columns(3)
    a[0].metric("Employees", f"{info['fullTimeEmployees']:,}" if info.get("fullTimeEmployees") else "—")
    a[1].metric("50-day average", inr(info.get("fiftyDayAverage")))
    a[2].metric("200-day average", inr(info.get("twoHundredDayAverage")))
    st.markdown("**Research further**")
    l = st.columns(4)
    if info.get("website"):
        l[0].link_button("Company website", info["website"], width="stretch")
    l[1].link_button("NSE quote", f"https://www.nseindia.com/get-quotes/equity?symbol={quote(sym)}", width="stretch")
    l[2].link_button("Screener.in", f"https://www.screener.in/company/{quote(sym)}/consolidated/", width="stretch")
    l[3].link_button("Annual reports (NSE)",
                     f"https://www.nseindia.com/companies-listing/corporate-filings-annual-reports?symbol={quote(sym)}",
                     width="stretch")

st.caption(f"Data from Yahoo Finance, loaded {datetime.now():%d %b %Y, %I:%M %p}. Educational tool, not investment "
           "advice. Check the company's filings on NSE before deciding.")
