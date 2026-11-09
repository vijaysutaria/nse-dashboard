"""Long-term quality / growth / valuation scoring on weekly prices plus fundamentals."""
import pandas as pd

VERDICT_COLORS = {"ACCUMULATE": "#1a7f37", "QUALITY: WAIT FOR DIP": "#0969da",
                  "WATCHLIST": "#9a6700", "AVOID": "#cf222e"}


# ---------------------------------------------------------------- analytics
def cagr(close: pd.Series, years: float) -> float | None:
    n = int(round(52 * years))
    if len(close) <= n:
        return None
    return (close.iloc[-1] / close.iloc[-1 - n]) ** (1 / years) - 1


def sector_pe_medians(funds: dict[str, dict]) -> tuple[dict[str, float], float]:
    df = pd.DataFrame([{"sector": f.get("sector"), "pe": f.get("trailingPE")} for f in funds.values()])
    df = df[(df.pe > 0) & (df.pe < 200)]
    overall = df.pe.median()
    by_sector = df.groupby("sector").pe.agg(["median", "count"])
    return {s: r["median"] for s, r in by_sector.iterrows() if r["count"] >= 2}, overall


def evaluate(f: dict, w: pd.DataFrame, sector_pe: float) -> dict:
    """Score 0-100 on the metrics available, with a checklist explaining every point."""
    close = w.Close
    ma40 = close.rolling(40).mean().iloc[-1]
    price = close.iloc[-1]
    checks = []

    def add(metric, value, earned, mx, bench):
        checks.append(dict(Metric=metric, Value=value, Points=f"{earned}/{mx}", Benchmark=bench,
                           _e=earned, _m=mx))

    roe = f.get("returnOnEquity")
    if roe is not None:
        add("Return on equity", f"{roe * 100:.1f}%",
            20 if roe >= .20 else 14 if roe >= .15 else 7 if roe >= .10 else 0, 20, "≥20% excellent · ≥15% good")
    de = f.get("debtToEquity")
    if de is not None and f.get("sector") != "Financial Services":
        add("Debt / equity", f"{de / 100:.2f}", 15 if de < 50 else 8 if de < 100 else 0, 15,
            "<0.5 strong · <1.0 acceptable")
    pm = f.get("profitMargins")
    if pm is not None:
        add("Net profit margin", f"{pm * 100:.1f}%", 10 if pm >= .15 else 5 if pm >= .08 else 0, 10,
            "≥15% strong · ≥8% fair")
    eg = f.get("earningsGrowth")
    if eg is not None:
        add("Earnings growth (YoY)", f"{eg * 100:+.1f}%", 10 if eg > .10 else 5 if eg > 0 else 0, 10,
            ">10% strong · >0% positive")
    rg = f.get("revenueGrowth")
    if rg is not None:
        add("Revenue growth (YoY)", f"{rg * 100:+.1f}%", 10 if rg > .10 else 5 if rg > 0 else 0, 10,
            ">10% strong · >0% positive")
    c5 = cagr(close, 5)
    if c5 is not None:
        add("5-year price CAGR", f"{c5 * 100:+.1f}%", 10 if c5 > .12 else 5 if c5 > 0 else 0, 10,
            ">12% beats typical index return")

    pe = f.get("trailingPE")
    peg = rel = None
    if f:  # only judge valuation when fundamentals were fetched at all
        if pe is not None and pe > 0:
            if eg is not None and eg > 0:
                peg = pe / (min(eg, 0.5) * 100)
            rel = pe / sector_pe if sector_pe else None
            if peg is not None:
                pts = 15 if peg < 1.5 else 8 if peg < 2.5 else 0
                add("Valuation (PEG)", f"P/E {pe:.1f} · PEG {peg:.2f}", pts, 15, "PEG <1.5 cheap for growth · <2.5 fair")
            else:
                pts = 15 if rel and rel < 0.9 else 8 if rel and rel < 1.3 else 0
                add("Valuation (vs sector P/E)", f"P/E {pe:.1f} vs {sector_pe:.1f}", pts, 15,
                    "<0.9× sector cheap · <1.3× fair")
        else:
            add("Valuation", "Loss-making / no P/E", 0, 15, "Needs positive earnings")
    add("Long-term trend", "Above 40-week avg" if price > ma40 else "Below 40-week avg",
        10 if price > ma40 else 0, 10, "Price above ~200-day / 40-week average")

    earned, mx = sum(c["_e"] for c in checks), sum(c["_m"] for c in checks)
    score = round(earned / mx * 100) if mx else 0
    expensive = (peg is not None and peg >= 2.5) or (rel is not None and rel >= 1.5) or price > ma40 * 1.20
    if score >= 70:
        verdict = "QUALITY: WAIT FOR DIP" if expensive else "ACCUMULATE"
    elif score >= 55:
        verdict = "WATCHLIST"
    else:
        verdict = "AVOID"
    return dict(score=score, verdict=verdict, checks=checks, coverage=mx, price=price, ma40=ma40,
                buy_below=ma40 * 1.05, high52=w.High.iloc[-52:].max(), pe=pe, peg=peg, c5=c5,
                c1=cagr(close, 1), c3=cagr(close, 3), c10=cagr(close, 10))


def color_verdict(v):
    return f"color: white; background-color: {VERDICT_COLORS.get(v, '#6e7781')}; font-weight: 600"


def pct(x):
    return None if x is None or pd.isna(x) else x * 100
