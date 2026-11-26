"""Record today's swing and long-term signals for the Nifty 100 so their real track record can be measured.

Runs every weekday after market close from GitHub Actions (.github/workflows/record-signals.yml),
or by hand:  python record_signals.py
Uses DATABASE_URL like the app (hosted Postgres in the cloud, local SQLite otherwise).
"""
import logging

from common import fetch_fundamentals, fetch_prices
from db import log_signals
from scoring import evaluate, sector_pe_medians
from signals import add_indicators, score_row, signal
from universes import DEFAULT_UNIVERSE, universe


def compute_today(symbols: list[str] | None = None) -> list[dict]:
    symbols = symbols or universe(DEFAULT_UNIVERSE)
    rows = []
    for sym, df in fetch_prices(tuple(symbols)).items():
        d = add_indicators(df)
        i = len(d) - 1
        rows.append(dict(run_date=d.index[-1].date(), symbol=sym, strategy="swing", signal=signal(d, i),
                         score=float(score_row(d, i)[0]), price=float(d.Close.iloc[-1])))

    weekly = fetch_prices(tuple(symbols), period="10y", interval="1wk", min_rows=60)
    funds = fetch_fundamentals(tuple(symbols))
    sector_pe, overall_pe = sector_pe_medians(funds)
    last_day = {r["symbol"]: r["run_date"] for r in rows}
    for sym, w in weekly.items():
        f = funds.get(sym) or {}
        if not f or sym not in last_day:
            continue
        r = evaluate(f, w, sector_pe.get(f.get("sector"), overall_pe))
        rows.append(dict(run_date=last_day[sym], symbol=sym, strategy="long", signal=r["verdict"],
                         score=float(r["score"]), price=float(r["price"])))
    return rows


if __name__ == "__main__":
    logging.getLogger("streamlit").setLevel(logging.ERROR)
    rows = compute_today()
    n = log_signals(rows)
    days = sorted({str(r["run_date"]) for r in rows})
    print(f"Recorded {n} signals ({sum(r['strategy'] == 'swing' for r in rows)} swing, "
          f"{sum(r['strategy'] == 'long' for r in rows)} long-term) for {', '.join(days)}")
    if n < 120:
        raise SystemExit("Too few signals recorded: Yahoo data may have failed.")
