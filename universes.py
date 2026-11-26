"""Stock lists: Nifty 50/100/200/500 and every NSE-listed company.

Refreshed daily from NSE / Nifty Indices, falling back to the copies bundled in ./lists if those sites
can't be reached (they sometimes block cloud servers).
"""
import io
import os
from urllib.request import Request, urlopen

import pandas as pd
import streamlit as st

LISTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lists")
UNIVERSES = {"Nifty 50": "ind_nifty50list.csv", "Nifty 100": "ind_nifty100list.csv",
             "Nifty 200": "ind_nifty200list.csv", "Nifty 500": "ind_nifty500list.csv"}
DEFAULT_UNIVERSE = "Nifty 100"
ALL_NSE_FILE = "EQUITY_L.csv"
URLS = {**{f: f"https://niftyindices.com/IndexConstituent/{f}" for f in UNIVERSES.values()},
        ALL_NSE_FILE: f"https://nsearchives.nseindia.com/content/equities/{ALL_NSE_FILE}"}
USER_AGENT = "nse-dashboard/1.0 (+https://github.com/vijaysutaria/nse-dashboard)"


def _read(fname: str) -> pd.DataFrame:
    try:
        req = Request(URLS[fname], headers={"User-Agent": USER_AGENT, "Accept": "*/*"})  # no Accept = request stalls
        raw = urlopen(req, timeout=8).read()
        df = pd.read_csv(io.BytesIO(raw))
        if len(df) >= 40:
            return df
    except Exception:
        pass
    return pd.read_csv(os.path.join(LISTS_DIR, fname))


@st.cache_data(ttl=86400, show_spinner=False)
def universe(name: str = DEFAULT_UNIVERSE) -> list[str]:
    df = _read(UNIVERSES[name])
    df.columns = df.columns.str.strip()
    symbols = df["Symbol"].dropna().astype(str).str.strip()
    # NSE lists placeholders like DUMMYHEG while an index change is pending: they aren't tradable stocks.
    return list(dict.fromkeys(s for s in symbols if not s.startswith("DUMMY")))


@st.cache_data(ttl=86400, show_spinner=False)
def all_nse() -> pd.DataFrame:
    """Every NSE-listed company: columns symbol, name."""
    df = _read(ALL_NSE_FILE)
    df.columns = df.columns.str.strip()
    out = pd.DataFrame({"symbol": df["SYMBOL"].astype(str).str.strip(),
                        "name": df["NAME OF COMPANY"].astype(str).str.strip()})
    return out.drop_duplicates("symbol").sort_values("symbol").reset_index(drop=True)


def universe_picker(prefix: str, choices: tuple[str, ...] = tuple(UNIVERSES),
                    default: str = DEFAULT_UNIVERSE, help: str | None = None) -> tuple[list[str], str]:
    """Sidebar controls: which index to scan plus any extra symbols. Returns (symbols, list name)."""
    name = st.sidebar.selectbox("Stocks to scan", choices, index=choices.index(default), key=f"{prefix}_list",
                                help=help or "Bigger lists take longer on first load each day (Nifty 500 ≈ 1–2 min).")
    extra = st.sidebar.text_input("Add more NSE symbols (comma-separated)", placeholder="IRCTC, DMART, HAL",
                                  key=f"{prefix}_extra")
    symbols = universe(name)
    if extra:
        symbols = list(dict.fromkeys(symbols + [s.strip().upper() for s in extra.split(",") if s.strip()]))
    return symbols, name
