"""
simulator.py
------------
Discrete-event simulation of one operating day in a dark store.

Model
-----
Orders arrive at their generated timestamps. A pool of `n_pickers` associates
serves them FIFO; an order starts as soon as any picker frees up. Service time
is the exact return-routing tour over the bins currently holding the ordered
SKUs, so it depends on the assignment in force at that moment.

Re-slotting labour is charged to the SAME picker pool. This is the crux of the
model. If re-slotting were free the optimal policy would trivially be to
re-slot continuously; charging it to picker capacity means every move steals
seconds from order fulfilment, which is what produces the inverted-U in the
frequency experiment. `dedicated_reslotter=True` shows what changes when the
store staffs the task separately.

Tour times for a whole bucket are computed in one vectorised call before the
event loop runs, so the loop itself only does queueing arithmetic.

SLA: in-store fulfilment time, order accepted -> tote handed to the rider.
Industry practice targets under three minutes for this stage of a ten-minute
promise, so 180 s is the default breach threshold.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass

from layout import DarkStore


@dataclass
class SimConfig:
    n_pickers: int = 5
    sla_seconds: float = 180.0
    bucket_hours: int = 2
    dedicated_reslotter: bool = False
    pack_seconds: float = 22.0
    service_cv: float = 0.13
    seed: int = 11


@dataclass
class SimResult:
    mean_fulfil: float
    p95_fulfil: float
    p99_fulfil: float
    sla_breach_rate: float
    mean_pick_time: float
    mean_queue_wait: float
    mean_walk_m: float
    picker_utilisation: float
    total_move_seconds: float
    orders: int
    per_order: pd.DataFrame


def prepare_lines(lines: pd.DataFrame) -> dict[int, np.ndarray]:
    return {k: v.to_numpy() for k, v in lines.groupby("order_id")["sku_id"]}


def _pad(order_ids, lines_map):
    L = max(len(lines_map[o]) for o in order_ids)
    B = np.zeros((len(order_ids), L), dtype=int)
    M = np.zeros((len(order_ids), L), dtype=bool)
    for i, o in enumerate(order_ids):
        b = lines_map[o]
        B[i, :len(b)] = b
        M[i, :len(b)] = True
    return B, M


def simulate_day(orders_day: pd.DataFrame,
                 lines_map: dict[int, np.ndarray],
                 schedule: list[np.ndarray],
                 store: DarkStore,
                 cfg: SimConfig,
                 reslot_seconds_by_bucket: np.ndarray | None = None
                 ) -> SimResult:
    rng = np.random.default_rng(cfg.seed)
    o = orders_day.sort_values("t_sec").reset_index(drop=True)
    n_b = len(schedule)
    bucket = np.minimum(o["bucket"].to_numpy(), n_b - 1)
    oid = o["order_id"].to_numpy()
    t_arr = o["t_sec"].to_numpy(dtype=float)

    # --- vectorised service times, one batch per bucket --- #
    pick_t = np.zeros(len(o))
    walk_m = np.zeros(len(o))
    n_lines = np.array([len(lines_map[x]) for x in oid])

    for b in range(n_b):
        sel = np.where(bucket == b)[0]
        if sel.size == 0:
            continue
        B, M = _pad(oid[sel], lines_map)
        bins = schedule[b][B]
        walk_m[sel] = store.batch_tour_distance(bins, M)
        pick_t[sel] = store.batch_tour_time(bins, M) + cfg.pack_seconds

    pick_t *= rng.lognormal(0.0, cfg.service_cv, len(o))

    # --- FIFO event loop --- #
    n_p = cfg.n_pickers
    free_at = np.zeros(n_p)
    busy = np.zeros(n_p)
    bucket_len = cfg.bucket_hours * 3600
    rs = (np.zeros(n_b) if reslot_seconds_by_bucket is None
          else np.asarray(reslot_seconds_by_bucket, dtype=float))
    charged = np.zeros(n_b, dtype=bool)

    start_arr = np.empty(len(o))
    end_arr = np.empty(len(o))

    for k in range(len(o)):
        b = int(bucket[k])
        if not charged[b]:
            charged[b] = True
            if rs[b] > 0 and not cfg.dedicated_reslotter:
                share = rs[b] / n_p
                free_at = np.maximum(free_at, b * bucket_len) + share
                busy += share

        p = int(np.argmin(free_at))
        st = max(t_arr[k], free_at[p])
        en = st + pick_t[k]
        free_at[p] = en
        busy[p] += pick_t[k]
        start_arr[k], end_arr[k] = st, en

    per = pd.DataFrame({
        "order_id": oid, "t_sec": t_arr, "bucket": bucket,
        "queue_wait": start_arr - t_arr, "pick_time": pick_t,
        "fulfil_time": end_arr - t_arr, "walk_m": walk_m, "n_lines": n_lines})

    horizon = max(t_arr.max(), 1.0)
    return SimResult(
        mean_fulfil=float(per.fulfil_time.mean()),
        p95_fulfil=float(per.fulfil_time.quantile(0.95)),
        p99_fulfil=float(per.fulfil_time.quantile(0.99)),
        sla_breach_rate=float((per.fulfil_time > cfg.sla_seconds).mean()),
        mean_pick_time=float(per.pick_time.mean()),
        mean_queue_wait=float(per.queue_wait.mean()),
        mean_walk_m=float(per.walk_m.mean()),
        picker_utilisation=float(busy.sum() / (n_p * horizon)),
        total_move_seconds=float(rs.sum()),
        orders=len(per),
        per_order=per)
