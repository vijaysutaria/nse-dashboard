"""Smoke test: every page renders for a signed-in user, against a throwaway database and live Yahoo data.

Run from the project folder:  .venv/bin/python tests/smoke_test.py
"""
import os
import sys
import tempfile

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ["DATABASE_URL"] = f"sqlite:///{tempfile.mkdtemp()}/test.db"
sys.path.insert(0, APP)
os.chdir(APP)

from streamlit.testing.v1 import AppTest  # noqa: E402

import db  # noqa: E402

failed = False


def check(label, at):
    global failed
    errs = [e.value for e in at.exception]
    failed |= bool(errs)
    print(f"{label}: {'OK' if not errs else errs}")
    return at


assert db.create_user("tester1", "correct-horse-1") is None
user = db.verify_user("tester1", "correct-horse-1")
print("db + auth: OK")


def page(name, timeout=600, **state):
    at = AppTest.from_file(f"{APP}/{name}", default_timeout=timeout)
    at.session_state["user"] = user
    for k, v in state.items():
        at.session_state[k] = v
    return at.run()


for name in ["long_term.py", "app.py", "intraday.py", "track_record.py"]:
    check(name, page(name))

for sym in ["TCS", "HDFCBANK", "ETERNAL", "M&M", "IRCTC"]:
    at = check(f"stock.py {sym}", page("stock.py", 240, detail_symbol=sym))
    print(f"   title={at.title[0].value if at.title else '?'} tabs={len(at.tabs)}")

check("home.py logged out", AppTest.from_file(f"{APP}/home.py", default_timeout=60).run())
sys.exit(1 if failed else 0)
