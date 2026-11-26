"""Strategy check: does the dashboard's advice actually work?

1. Backtest: the swing rules on every Nifty 100 stock over 10 years, with trading costs, against buy-and-hold.
2. Track record: what really happened after each signal the dashboard recorded (forward-only, no hindsight).
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import fetch_index, fetch_prices
from universes import DEFAULT_UNIVERSE, universe
from db import load_signal_log, log_signals
from signals import add_indicators, backtest
from views import CLICK_HINT, open_details_on_select

HORIZONS = {"1 week": 5, "1 month": 21, "3 months": 63, "6 months": 126}
GOOD_IF_UP = {"BUY", "WATCH", "ACCUMULATE", "QUALITY: WAIT FOR DIP"}  # a right call = beat the Nifty
MIN_SAMPLE = 30


def cagr(total: float, years: float) -> float:
    return (1 + total) ** (1 / years) - 1 if years > 0 and total > -1 else np.nan


@st.cache_data(ttl=86400, show_spinner=False)
def run_backtest(atr_stop: float, rr: float, cost: float):
    data = fetch_prices(tuple(universe(DEFAULT_UNIVERSE)), period="10y")
    nifty = fetch_index("^NSEI", "10y")
    per_stock, trades = [], []
    for sym, df in data.items():
        d = add_indicators(df)
        tr, _ = backtest(d, atr_stop, rr, cost)
        start, end = d.index[200], d.index[-1]
        years = (end - start).days / 365.25
        total = float(np.prod(1 + tr.Return_pct / 100) - 1) if len(tr) else 0.0
        eq = np.r_[1.0, np.cumprod(1 + tr.Return_pct.to_numpy() / 100)]
        bh = d.Close.iloc[-1] / d.Close.iloc[200] - 1
        n = nifty[(nifty.index >= start) & (nifty.index <= end)]
        per_stock.append({
            "Symbol": sym, "From": start.date(), "Years": years, "Trades": len(tr),
            "Win rate %": (tr.Return_pct > 0).mean() * 100 if len(tr) else np.nan,
            "Strategy CAGR %": cagr(total, years) * 100, "Buy & hold CAGR %": cagr(bh, years) * 100,
            "Nifty CAGR %": cagr(n.iloc[-1] / n.iloc[0] - 1, years) * 100 if len(n) > 1 else np.nan,
            "Worst drawdown %": (eq / np.maximum.accumulate(eq) - 1).min() * 100,
            "Time invested %": tr.Days.sum() / max(len(d) - 200, 1) * 100})
        trades.append(tr.assign(Symbol=sym))
    ps = pd.DataFrame(per_stock)
    ps["Beat buy & hold?"] = np.where(ps["Strategy CAGR %"] > ps["Buy & hold CAGR %"], "✅", "❌")
    return ps, pd.concat(trades, ignore_index=True)


def forward_returns(log: pd.DataFrame, closes: dict[str, pd.Series], nifty: pd.Series) -> pd.DataFrame:
    """Return after each horizon from the signal day's close, plus the same for the Nifty."""
    out = []
    for r in log.itertuples():
        s = closes.get(r.symbol)
        if s is None or s.empty:
            continue
        pos = s.index.searchsorted(pd.Timestamp(r.run_date))
        if pos >= len(s):
            continue
        row = {"run_date": r.run_date, "symbol": r.symbol, "strategy": r.strategy, "signal": r.signal}
        for lab, h in HORIZONS.items():
            if pos + h < len(s):
                ret = s.iloc[pos + h] / s.iloc[pos] - 1
                n0 = nifty.asof(s.index[pos]) if len(nifty) else np.nan
                n1 = nifty.asof(s.index[pos + h]) if len(nifty) else np.nan
                row[lab] = ret
                row[f"{lab} vs Nifty"] = ret - (n1 / n0 - 1)
        out.append(row)
    return pd.DataFrame(out)


st.title("📏 Strategy check")
st.caption("Does following this dashboard actually make money? Two honest tests. "
           "Educational tool, not investment advice.")
tab_bt, tab_tr = st.tabs(["🧪 Backtest: swing rules, 10 years", "📒 Live track record"])

# ---------------------------------------------------------------- backtest
with tab_bt:
    c = st.columns(3)
    atr_stop = c[0].select_slider("Stop-loss (× ATR)", [1.0, 1.5, 2.0, 2.5, 3.0], value=2.0, key="bt_atr")
    rr = c[1].select_slider("Target (reward : risk)", [1.0, 1.5, 2.0, 2.5, 3.0], value=2.0, key="bt_rr")
    cost = c[2].select_slider("Round-trip cost %", [0.0, 0.2, 0.4, 0.6, 0.8], value=0.4, key="bt_cost",
                              help="Brokerage + STT (0.1% each side on delivery) + stamp duty + exchange fees "
                                   "+ slippage. About 0.3–0.5% for a typical delivery trade.")
    with st.spinner("Testing the rules on 10 years of daily data for 100 stocks (first run ≈ 1 min)…"):
        ps, trades = run_backtest(atr_stop, rr, cost)

    if ps.empty or trades.empty:
        st.error("Couldn't load enough price history to run the backtest. Try again later.")
    else:
        strat, bh, nif = ps["Strategy CAGR %"].mean(), ps["Buy & hold CAGR %"].mean(), ps["Nifty CAGR %"].median()
        beat = int((ps["Beat buy & hold?"] == "✅").sum())
        wins, losses = trades[trades.Return_pct > 0], trades[trades.Return_pct <= 0]
        pf = wins.Return_pct.sum() / -losses.Return_pct.sum() if len(losses) and losses.Return_pct.sum() else np.nan

        good = strat > bh and strat > nif
        (st.success if good else st.error)(
            f"**Verdict:** following every swing BUY/SELL signal earned **{strat:.1f}% a year** on average per stock, "
            f"versus **{bh:.1f}%** for simply buying and holding the same stocks and **{nif:.1f}%** for the "
            f"Nifty 50 index. It beat buy-and-hold on **{beat} of {len(ps)}** stocks. "
            + ("The rules have added value in this test, but past results can still fail in future."
               if good else "**The rules have not beaten simply holding.** Treat the swing BUY/SELL signals as "
                            "ideas to research, not as reasons to trade."))

        k = st.columns(6)
        k[0].metric("Trades tested", f"{len(trades):,}")
        k[1].metric("Win rate", f"{len(wins) / len(trades) * 100:.0f}%")
        k[2].metric("Avg win", f"{wins.Return_pct.mean():+.1f}%")
        k[3].metric("Avg loss", f"{losses.Return_pct.mean():+.1f}%")
        k[4].metric("Avg per trade", f"{trades.Return_pct.mean():+.2f}%",
                    help="Expectancy: what one trade earns on average after costs. Below 0 means losing over time.")
        k[5].metric("Profit factor", f"{pf:.2f}", help="Total gains ÷ total losses. Above 1.3 is decent; below 1 loses.")

        by_year = (trades.assign(Year=pd.to_datetime(trades.Exit).dt.year).groupby("Year")
                   .agg(Trades=("Return_pct", "size"), **{"Win rate %": ("Return_pct", lambda r: (r > 0).mean() * 100),
                                                          "Avg return %": ("Return_pct", "mean")}))
        y1, y2 = st.columns([3, 2])
        fig = go.Figure(go.Bar(x=by_year.index.astype(str), y=by_year["Avg return %"],
                               marker_color=np.where(by_year["Avg return %"] >= 0, "#1a7f37", "#cf222e"),
                               text=[f"{v:+.2f}%" for v in by_year["Avg return %"]], textposition="outside"))
        fig.update_layout(title="Average return per trade, by year", height=330, margin=dict(t=40, b=10),
                          yaxis_title="% per trade")
        y1.plotly_chart(fig, width="stretch")
        fig = go.Figure(go.Histogram(x=trades.Return_pct.clip(-20, 30), nbinsx=50, marker_color="#0969da"))
        fig.add_vline(x=0, line_color="#6e7781")
        fig.update_layout(title="Spread of trade results (%)", height=330, margin=dict(t=40, b=10), bargap=0.05)
        y2.plotly_chart(fig, width="stretch")
        st.dataframe(by_year.style.format({"Win rate %": "{:.0f}", "Avg return %": "{:+.2f}"}), width="stretch")

        st.markdown(f"**Stock by stock.** {CLICK_HINT}")
        view = ps.sort_values("Strategy CAGR %", ascending=False).reset_index(drop=True)
        ev = st.dataframe(view.style.format({"Years": "{:.1f}", "Win rate %": "{:.0f}", "Strategy CAGR %": "{:+.1f}",
                                             "Buy & hold CAGR %": "{:+.1f}", "Nifty CAGR %": "{:+.1f}",
                                             "Worst drawdown %": "{:.0f}", "Time invested %": "{:.0f}"}, na_rep="—"),
                          hide_index=True, width="stretch", height=420, on_select="rerun",
                          selection_mode="single-row", key="bt_stock_table")
        open_details_on_select(ev, view.Symbol.tolist(), "bt_stock_table")

        with st.expander("What this test does, and its limits"):
            st.markdown(f"""
- **Rules tested:** exactly the swing screener's rules. Buy at the next day's open after a BUY signal; sell at the stop-loss
  ({atr_stop}× ATR), the target ({rr}:1), or the next open after a SELL / AVOID signal. One position per stock at a time.
- **Costs:** {cost}% is taken off every round trip. If a day opens beyond the stop or target, the fill is at that open.
- **Fair comparison:** buy-and-hold uses the same stock over the same dates. Money sitting idle between trades earns
  nothing here; in reality it could earn ~6–7% a year in a liquid fund, which would help the strategy a little.
- **Survivorship bias:** it tests *today's* Nifty 100, which includes companies that did well enough to stay in the index.
  That flatters buy-and-hold more than the strategy, but both look better than they would have in real time.
- **No hindsight in the rules:** they were written before this test and not tuned to it. Changing the sliders until the
  numbers look good *would* add hindsight, so treat the default settings as the honest result.
- **Not tested:** the long-term quality score. Yahoo only gives *today's* fundamentals, so testing it on past years
  would use information nobody had then. Its real test is the **Live track record** tab.
""")

# ---------------------------------------------------------------- track record
with tab_tr:
    log = load_signal_log()
    st.markdown("Every weekday after market close, the dashboard records each Nifty 100 stock's swing signal and "
                "long-term verdict. This tab then checks what the price **actually did** afterwards, compared with "
                "the Nifty 50. Nothing here uses hindsight, so after a few months it's the best evidence of "
                "whether the advice is any good.")
    b1, b2 = st.columns([1, 3])
    if b1.button("📥 Record today's signals now", help="Normally automatic. Safe to press: it replaces today's rows."):
        from record_signals import compute_today
        with st.spinner("Calculating today's signals for 100 stocks…"):
            n = log_signals(compute_today())
        st.toast(f"Recorded {n} signals")
        st.rerun()

    if log.empty:
        st.info("No signals recorded yet. The first automatic recording happens after today's market close, "
                "or press the button above.")
    else:
        first, last = log.run_date.min(), log.run_date.max()
        b2.markdown(f"**{len(log):,}** readings over **{log.run_date.nunique()}** trading days "
                    f"({first:%d %b %Y} – {last:%d %b %Y}).")
        c = st.columns(2)
        strategy = c[0].radio("Strategy", ["swing", "long"], horizontal=True, key="tr_strategy",
                              format_func=lambda s: {"swing": "Swing signals", "long": "Long-term verdicts"}[s])
        only_new = c[1].toggle("Only count new signals", value=True, key="tr_new",
                               help="A stock showing BUY ten days in a row counts once, on the first day. "
                                    "Counting every day would repeat the same bet and inflate the sample.")
        lg = log[log.strategy == strategy].sort_values(["symbol", "run_date"])
        if only_new:
            lg = lg[lg.signal != lg.groupby("symbol").signal.shift()]

        closes = {s: df.Close for s, df in fetch_prices(tuple(sorted(lg.symbol.unique()))).items()}
        fr = forward_returns(lg, closes, fetch_index("^NSEI", "2y"))

        rows = []
        for sig, g in fr.groupby("signal") if not fr.empty else []:
            row = {"Signal": sig, "Signals": len(g)}
            for lab in HORIZONS:
                if lab in g and g[lab].notna().any():
                    m = g[g[lab].notna()]
                    right = (m[f"{lab} vs Nifty"] > 0) if sig in GOOD_IF_UP else (m[f"{lab} vs Nifty"] < 0)
                    row[f"{lab}: matured"] = len(m)
                    row[f"{lab}: avg return %"] = m[lab].mean() * 100
                    row[f"{lab}: vs Nifty %"] = m[f"{lab} vs Nifty"].mean() * 100
                    row[f"{lab}: right call %"] = right.mean() * 100
            rows.append(row)
        summary = pd.DataFrame(rows)

        matured = int(fr["1 month"].notna().sum()) if "1 month" in fr else 0
        if matured < MIN_SAMPLE:
            st.warning(f"**Too early to judge.** Only {matured} signals are a month old so far. At least "
                       f"{MIN_SAMPLE} per signal type, ideally over several months of different market moods, are "
                       "needed before these numbers mean anything.")
        if not summary.empty:
            st.dataframe(summary.style.format(lambda v: f"{v:+.1f}" if isinstance(v, float) else v, na_rep="—"),
                         hide_index=True, width="stretch")
            st.caption("**Right call %** = for BUY / WATCH / ACCUMULATE, how often the stock beat the Nifty 50 over that "
                       "period; for SELL / AVOID, how often it lagged the Nifty. A coin flip scores about 50%.")

        st.markdown("**Latest recorded signals**")
        latest = log[log.run_date == last].pivot_table(index="symbol", columns="strategy", values="signal",
                                                       aggfunc="first").reset_index()
        st.dataframe(latest.rename(columns={"symbol": "Symbol", "swing": "Swing signal", "long": "Long-term verdict"}),
                     hide_index=True, width="stretch", height=320)
