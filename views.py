"""Navigation helpers shared by the pages."""
import streamlit as st

DETAILS_PAGE = "stock.py"
CLICK_HINT = "Click the box at the left of any row to open that stock's full details."


def goto_details(symbol: str) -> None:
    st.session_state["detail_symbol"] = symbol
    st.switch_page(DETAILS_PAGE)


def open_details_on_select(event, symbols: list[str], key: str) -> None:
    """Call after a st.dataframe(..., on_select="rerun", key=key): opens the picked row's stock."""
    rows = event.selection.rows if event is not None else []
    if rows:
        symbol = symbols[rows[0]]
        st.session_state.pop(key, None)  # so coming back doesn't jump straight here again
        goto_details(symbol)
