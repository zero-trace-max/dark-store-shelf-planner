"""Smoke tests: the app renders without errors, its widgets work, and the live simulator reproduces experiment E1."""
from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
APP = str(ROOT / "streamlit_app.py")


def test_app_renders():
    at = AppTest.from_file(APP, default_timeout=180).run()
    assert not at.exception, at.exception
    assert len(at.tabs) == 5


def test_try_it_yourself_controls():
    at = AppTest.from_file(APP, default_timeout=180).run()
    at.selectbox[0].select_index(0).run()
    at.select_slider[0].set_value(3).run()
    assert not at.exception, at.exception


def test_simulator_reproduces_e1():
    from ui import data as D
    e1 = pd.read_csv(ROOT / "results" / "e1_policy_summary.csv").set_index("policy")
    for p in ["static_local_search", "static_abc", "dynamic_forecast"]:
        m = np.mean([D.simulate(d, p, 4)["mean"] for d in D.test_days()])
        assert abs(m / e1.loc[p, "mean_fulfil"] - 1) < 0.001
