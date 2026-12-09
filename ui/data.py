"""Cached data access for the app: experiment CSVs, the precomputed bundle, and a live one-day simulation."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "core"))

from layout import DarkStore, StoreConfig  # noqa: E402
from simulator import SimConfig, simulate_day  # noqa: E402

RES = ROOT / "results"
DATA = ROOT / "data"

POLICY_NAMES = {
    "random": "Random shelves",
    "static_abc": "Fast movers near the dock (ABC)",
    "static_abc_affinity": "ABC + group co-bought items",
    "static_local_search": "Optimised fixed layout",
    "dynamic_forecast": "Re-slot during the day",
    "dynamic_perfect_info": "Re-slot, perfect forecast",
}
LAYOUT_KEYS = {"Random shelves": "random", "Fast movers near the dock (ABC)": "abc",
               "ABC + group co-bought items": "affinity", "Optimised fixed layout": "local_search"}
BUCKETS = [f"{h:02d}:00" for h in range(5, 27, 2)]
BUCKETS = [b if int(b[:2]) < 24 else f"{int(b[:2]) - 24:02d}:00" for b in BUCKETS]


@st.cache_data
def csv(name: str) -> pd.DataFrame:
    return pd.read_csv(RES / f"{name}.csv")


@st.cache_resource
def bundle():
    return dict(np.load(DATA / "bundle.npz", allow_pickle=True))


@st.cache_resource
def store() -> DarkStore:
    return DarkStore(StoreConfig())


@st.cache_data
def hour_category() -> pd.DataFrame:
    return pd.read_csv(DATA / "hour_category.csv", index_col=0)


@st.cache_resource
def _orders_lines():
    b = bundle()
    orders = pd.DataFrame({"order_id": b["o_id"], "day": b["o_day"], "t_sec": b["o_t"],
                           "bucket": b["o_bucket"], "raining": b["o_rain"]})
    order = np.argsort(b["l_order"], kind="stable")
    lo, ls = b["l_order"][order], b["l_sku"][order]
    ids, start = np.unique(lo, return_index=True)
    parts = np.split(ls, start[1:])
    lines_map = {int(i): p.astype(np.int64) for i, p in zip(ids, parts)}
    return orders, lines_map


def test_days() -> list[int]:
    return [int(d) for d in bundle()["test_days"]]


def day_info(day: int) -> dict:
    orders, _ = _orders_lines()
    od = orders[orders.day == day]
    return {"orders": len(od), "rain": bool(od.raining.iloc[0]) if len(od) else False,
            "weekend": (day % 7) in (5, 6)}


@st.cache_data(show_spinner=False)
def simulate(day: int, policy: str, pickers: int) -> dict:
    """Replay one held-out day for a policy; returns summary + per-order fulfilment times by hour."""
    b = bundle()
    orders, lines_map = _orders_lines()
    od = orders[orders.day == day]
    n_b = 11
    rsec = None
    if policy == "dynamic_forecast":
        k = test_days().index(day)
        sched = [b["sched"][k][i].astype(np.int64) for i in range(n_b)]
        rsec = b["rsec"][k]
    else:
        key = {"random": "random", "static_abc": "abc", "static_abc_affinity": "affinity",
               "static_local_search": "local_search"}[policy]
        sched = [b[key].astype(np.int64)] * n_b
    r = simulate_day(od, lines_map, sched, store(), SimConfig(n_pickers=pickers, bucket_hours=2), rsec)
    return {"mean": r.mean_fulfil, "p95": r.p95_fulfil, "breach": r.sla_breach_rate,
            "walk": r.mean_walk_m, "util": r.picker_utilisation, "move_s": r.total_move_seconds,
            "orders": r.orders,
            "by_bucket": r.per_order.groupby("bucket")["fulfil_time"].mean().reindex(range(11)).tolist(),
            "n_by_bucket": r.per_order.groupby("bucket").size().reindex(range(11), fill_value=0).tolist()}
