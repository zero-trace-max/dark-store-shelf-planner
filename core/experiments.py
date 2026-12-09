"""
experiments.py -- full experimental programme for the dark store slotting study.

E0  static layout ladder     random / ABC / ABC+affinity / ABC+local-search
E1  policy comparison        best static vs dynamic vs perfect-information
E2  re-slot cadence          how often to re-slot within the day
E3  move pricing             threshold sweep: full labour cost vs opportunity cost
E4  demand volatility        does sharper intraday rotation help the dynamic policy
E5  rain days                shock response, split out of E1
E6  forecast quality         level accuracy vs the rank accuracy slotting needs
E7  staffing / congestion    where re-slotting pays: queueing amplification

Protocol: 84 simulated days, train on days 0-62, score days 63-83 only.
Every policy sees the same training information. Default staffing is 4 pickers.

Outputs: results/*.csv plus dashboard/data.js for the offline dashboard.
"""

from __future__ import annotations

import gc, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from layout import DarkStore, StoreConfig
from demand import DemandGenerator, DemandConfig
from forecast import (build_panel, IntradayForecaster, evaluate,
                      forecast_matrix, actual_matrix)
from slotting import (cooccurrence, slot_random, slot_abc, slot_abc_affinity,
                      refine_local_search, build_dynamic_schedule_exact)
from simulator import SimConfig, simulate_day, prepare_lines

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"; RESULTS.mkdir(exist_ok=True)
DASH = ROOT / "dashboard"; DASH.mkdir(exist_ok=True)

TRAIN_DAYS, N_BUCKETS, BUCKET_HOURS, N_DAYS = 63, 11, 2, 84
N_PICKERS = 4
THRESHOLD = 0.25        # chosen operating point, justified by E3
MOVE_BUDGET = 40
RESLOT_ITERS = 2500
BASKET_SAMPLE = 1000


def build_world(volatility=1.0, seed=7, n_days=N_DAYS):
    store = DarkStore(StoreConfig())
    gen = DemandGenerator(DemandConfig(volatility=volatility, seed=seed,
                                       n_days=n_days, rain_prob=0.30))
    orders, lines = gen.generate()
    orders["bucket"] = DemandGenerator.bucketise(orders, BUCKET_HOURS).to_numpy()
    demand = DemandGenerator.sku_bucket_demand(orders, lines, gen.cfg.n_skus,
                                               BUCKET_HOURS)
    rain = orders.groupby("day")["raining"].first()
    panel = build_panel(demand, gen.sku, rain, gen.cfg.n_skus, N_BUCKETS)
    return store, gen, orders, lines, panel


def static_velocity(panel, train_days, n_skus):
    tr = panel[panel["day"].isin(train_days)]
    return (tr.groupby("sku_id")["units"].sum()
            .reindex(range(n_skus), fill_value=0).to_numpy(float))


def train_baskets(orders, lines_map, train_days, cap=6000, seed=0):
    ids = orders[orders["day"].isin(train_days)]["order_id"].to_numpy()
    sel = np.random.default_rng(seed).permutation(ids)[:cap]
    return [lines_map[o] for o in sel]


def bucket_baskets(orders, lines_map, train_days, cap=BASKET_SAMPLE):
    """Historical baskets per intraday bucket, plus mean orders per bucket-day."""
    tr = orders[orders["day"].isin(train_days)]
    bb, ob = {}, []
    for b in range(N_BUCKETS):
        ids = tr[tr["bucket"] == b]["order_id"].to_numpy()
        ob.append(len(ids) / len(train_days))
        sel = np.random.default_rng(b).choice(ids, min(cap, len(ids)),
                                              replace=False)
        bb[b] = [lines_map[o] for o in sel]
    return bb, ob


def run_policy(name, sched_fn, test_days, orders, lines_map, store, simcfg,
               rsec_fn=None):
    recs = []
    for d in test_days:
        r = simulate_day(orders[orders["day"] == d], lines_map, sched_fn(d),
                         store, simcfg, rsec_fn(d) if rsec_fn else None)
        recs.append({"policy": name, "day": int(d),
                     "mean_fulfil": r.mean_fulfil, "p95_fulfil": r.p95_fulfil,
                     "sla_breach_rate": r.sla_breach_rate,
                     "mean_pick_time": r.mean_pick_time,
                     "mean_queue_wait": r.mean_queue_wait,
                     "mean_walk_m": r.mean_walk_m,
                     "picker_utilisation": r.picker_utilisation,
                     "reslot_seconds": r.total_move_seconds,
                     "orders": r.orders})
    return pd.DataFrame(recs)


def dyn_factory(base_slot, mats, bb, ob, store, threshold=THRESHOLD,
                every=1, budget=MOVE_BUDGET, iters=RESLOT_ITERS):
    cache = {}
    def _b(d):
        d = int(d)
        if d not in cache:
            s, st = build_dynamic_schedule_exact(
                base_slot, bb, ob, mats[d], store, reslot_every=every,
                horizon=3, move_budget=budget, threshold=threshold,
                iters=iters, n_pickers=N_PICKERS,
                bucket_seconds=BUCKET_HOURS * 3600)
            cache[d] = (s, st["per_bucket_seconds"], st)
        return cache[d]
    return (lambda d: _b(d)[0]), (lambda d: _b(d)[1]), cache


def summarise(e1, base_name):
    agg = (e1.groupby("policy", sort=False).agg(
        mean_fulfil=("mean_fulfil", "mean"), p95_fulfil=("p95_fulfil", "mean"),
        sla_breach_rate=("sla_breach_rate", "mean"),
        mean_pick_time=("mean_pick_time", "mean"),
        mean_queue_wait=("mean_queue_wait", "mean"),
        mean_walk_m=("mean_walk_m", "mean"),
        picker_utilisation=("picker_utilisation", "mean"),
        reslot_seconds=("reslot_seconds", "mean")).reset_index())
    base = agg.loc[agg.policy == base_name, "mean_fulfil"].iloc[0]
    agg["vs_best_static_pct"] = (agg["mean_fulfil"] / base - 1) * 100
    return agg


def main():
    t0 = time.time()
    print("world ...", flush=True)
    store, gen, orders, lines, panel = build_world()
    n_skus = gen.cfg.n_skus
    lines_map = prepare_lines(lines)
    td = np.arange(TRAIN_DAYS); te = np.arange(TRAIN_DAYS, N_DAYS)
    simcfg = SimConfig(n_pickers=N_PICKERS, bucket_hours=BUCKET_HOURS)
    rain = orders.groupby("day")["raining"].first()
    print(f"  {len(orders):,} orders  {len(lines):,} lines  "
          f"rain train/test {int(rain[:TRAIN_DAYS].sum())}/"
          f"{int(rain[TRAIN_DAYS:].sum())}", flush=True)

    # ---- E6 forecast ----
    print("E6 forecast ...", flush=True)
    fc = IntradayForecaster().fit(panel, td)
    yhat, ynaive = fc.predict(panel), fc.predict_naive(panel)
    tm = panel["day"].isin(te).to_numpy(); pt = panel[tm]
    e6 = pd.DataFrame([evaluate(pt, ynaive[tm], "seasonal_naive"),
                       evaluate(pt, yhat[tm], "gbdt"),
                       evaluate(pt, pt["units"].to_numpy(), "oracle")])
    e6.to_csv(RESULTS / "e6_forecast_quality.csv", index=False)
    print(e6.to_string(index=False), flush=True)

    # ---- E0 static ladder ----
    print("E0 static layouts ...", flush=True)
    vel = static_velocity(panel, td, n_skus)
    tb = train_baskets(orders, lines_map, td)
    tr_ids = set(orders[orders["day"].isin(td)]["order_id"])
    aff = cooccurrence(lines[lines["order_id"].isin(tr_ids)], n_skus)

    s_rand = slot_random(n_skus, store, seed=3)
    s_abc = slot_abc(vel, store)
    s_aff = slot_abc_affinity(vel, aff, store, n_clusters=13)
    s_loc, ls = refine_local_search(s_abc, tb, store, vel, iters=60000)
    print(f"  local search {ls['start_tour_m']:.2f} -> {ls['end_tour_m']:.2f} m",
          flush=True)

    from slotting import pad_baskets
    B, M = pad_baskets(tb)
    def mtour(s): return float(store.batch_tour_distance(s[B], M).mean())
    e0 = pd.DataFrame([{"layout": k, "train_tour_m": mtour(v)} for k, v in
                       [("random", s_rand), ("abc", s_abc),
                        ("abc_affinity", s_aff), ("abc_local_search", s_loc)]])
    e0["vs_abc_pct"] = (e0.train_tour_m / e0.loc[1, "train_tour_m"] - 1) * 100
    e0.to_csv(RESULTS / "e0_static_layouts.csv", index=False)
    print(e0.to_string(index=False), flush=True)

    bb, ob = bucket_baskets(orders, lines_map, td)
    fmat = {int(d): forecast_matrix(panel, yhat, d, n_skus, N_BUCKETS) for d in te}
    amat = {int(d): actual_matrix(panel, d, n_skus, N_BUCKETS) for d in te}
    const = lambda s: (lambda d: [s] * N_BUCKETS)

    # ---- E1 policies ----
    print("E1 policies ...", flush=True)
    frames = [run_policy("random", const(s_rand), te, orders, lines_map, store, simcfg),
              run_policy("static_abc", const(s_abc), te, orders, lines_map, store, simcfg),
              run_policy("static_abc_affinity", const(s_aff), te, orders, lines_map, store, simcfg),
              run_policy("static_local_search", const(s_loc), te, orders, lines_map, store, simcfg)]
    dS, dR, dC = dyn_factory(s_loc, fmat, bb, ob, store)
    frames.append(run_policy("dynamic_forecast", dS, te, orders, lines_map,
                             store, simcfg, dR))
    oS, oR, oC = dyn_factory(s_loc, amat, bb, ob, store)
    frames.append(run_policy("dynamic_perfect_info", oS, te, orders, lines_map,
                             store, simcfg, oR))
    e1 = pd.concat(frames, ignore_index=True)
    e1.to_csv(RESULTS / "e1_policy_days.csv", index=False)
    agg = summarise(e1, "static_local_search")
    agg.to_csv(RESULTS / "e1_policy_summary.csv", index=False)
    print(agg.to_string(index=False), flush=True)
    mv = np.mean([c[2]["total_moves"] for c in dC.values()])
    print(f"  dynamic moves/day {mv:.0f}", flush=True)

    # ---- E3 threshold (move pricing) ----
    print("E3 move pricing ...", flush=True)
    rows = []
    for th in [1.0, 0.5, 0.25, 0.1, 0.0]:
        sF, rF, c = dyn_factory(s_loc, fmat, bb, ob, store, threshold=th)
        df = run_policy(f"t{th}", sF, te, orders, lines_map, store, simcfg, rF)
        rows.append({"threshold": th,
                     "mean_fulfil": df.mean_fulfil.mean(),
                     "p95_fulfil": df.p95_fulfil.mean(),
                     "sla_breach_rate": df.sla_breach_rate.mean(),
                     "mean_pick_time": df.mean_pick_time.mean(),
                     "moves_per_day": np.mean([x[2]["total_moves"] for x in c.values()]),
                     "reslot_seconds": df.reslot_seconds.mean()})
        print(f"  th={th}: fulfil {rows[-1]['mean_fulfil']:.2f}  "
              f"moves {rows[-1]['moves_per_day']:.0f}", flush=True)
    e3 = pd.DataFrame(rows)
    base = agg.loc[agg.policy == "static_local_search", "mean_fulfil"].iloc[0]
    e3["vs_static_pct"] = (e3.mean_fulfil / base - 1) * 100
    e3.to_csv(RESULTS / "e3_move_pricing.csv", index=False)

    # ---- E2 cadence ----
    print("E2 cadence ...", flush=True)
    rows = []
    for every in [1, 2, 3, 6, 999]:
        sF, rF, c = dyn_factory(s_loc, fmat, bb, ob, store, every=every)
        df = run_policy(f"e{every}", sF, te, orders, lines_map, store, simcfg, rF)
        rows.append({"reslot_every_buckets": every,
                     "reslots_per_day": sum(1 for b in range(N_BUCKETS) if b % every == 0),
                     "mean_fulfil": df.mean_fulfil.mean(),
                     "p95_fulfil": df.p95_fulfil.mean(),
                     "sla_breach_rate": df.sla_breach_rate.mean(),
                     "moves_per_day": np.mean([x[2]["total_moves"] for x in c.values()]),
                     "reslot_seconds": df.reslot_seconds.mean()})
    e2 = pd.DataFrame(rows)
    e2["vs_static_pct"] = (e2.mean_fulfil / base - 1) * 100
    e2.to_csv(RESULTS / "e2_reslot_cadence.csv", index=False)
    print(e2.to_string(index=False), flush=True)

    # ---- E7 staffing ----
    print("E7 staffing ...", flush=True)
    rows = []
    for npk in [3, 4, 5, 6]:
        cfg = SimConfig(n_pickers=npk, bucket_hours=BUCKET_HOURS)
        a = run_policy("static", const(s_loc), te, orders, lines_map, store, cfg)
        b_ = run_policy("dynamic", dS, te, orders, lines_map, store, cfg, dR)
        rows.append({"pickers": npk,
                     "static_mean_fulfil": a.mean_fulfil.mean(),
                     "dynamic_mean_fulfil": b_.mean_fulfil.mean(),
                     "static_p95": a.p95_fulfil.mean(),
                     "dynamic_p95": b_.p95_fulfil.mean(),
                     "static_sla": a.sla_breach_rate.mean(),
                     "dynamic_sla": b_.sla_breach_rate.mean(),
                     "static_util": a.picker_utilisation.mean(),
                     "improvement_pct": (1 - b_.mean_fulfil.mean()
                                         / a.mean_fulfil.mean()) * 100})
        print(f"  {npk} pickers: gain {rows[-1]['improvement_pct']:+.2f}%",
              flush=True)
    e7 = pd.DataFrame(rows)
    e7.to_csv(RESULTS / "e7_staffing.csv", index=False)

    # ---- E5 rain split ----
    e5 = (e1.merge(rain.rename("raining"), left_on="day", right_index=True)
          .groupby(["policy", "raining"], sort=False)
          .agg(mean_fulfil=("mean_fulfil", "mean"),
               sla_breach_rate=("sla_breach_rate", "mean"),
               n_days=("day", "size")).reset_index())
    e5.to_csv(RESULTS / "e5_rain.csv", index=False)

    # ---- day-in-the-life for the dashboard ----
    print("day-in-the-life ...", flush=True)
    test_rain = [int(d) for d in te if rain[d]]
    dd = test_rain[0] if test_rain else int(te[0])
    odd = orders[orders["day"] == dd]
    ra = simulate_day(odd, lines_map, const(s_loc)(dd), store, simcfg)
    rb = simulate_day(odd, lines_map, dS(dd), store, simcfg, dR(dd))
    def series(r):
        g = r.per_order.groupby("bucket")
        return {"fulfil": g["fulfil_time"].mean().reindex(range(N_BUCKETS)).round(1).fillna(0).tolist(),
                "p95": g["fulfil_time"].quantile(.95).reindex(range(N_BUCKETS)).round(1).fillna(0).tolist(),
                "orders": g.size().reindex(range(N_BUCKETS)).fillna(0).astype(int).tolist()}
    dil = {"day": dd, "raining": bool(rain[dd]),
           "static": series(ra), "dynamic": series(rb),
           "moves_by_bucket": (np.array(dC[dd][1]) / 60).round(1).tolist()}

    # aisle heat + hot categories per bucket, dynamic vs static
    sched = dS(dd)
    heat_dyn, heat_stat, topcats = [], [], []
    for b in range(N_BUCKETS):
        u = amat[dd][b]
        for hh, ss in [(heat_dyn, sched[b]), (heat_stat, s_loc)]:
            au = np.zeros(store.cfg.n_aisles)
            np.add.at(au, store.bin_aisle[ss], u)
            hh.append(np.round(au, 1).tolist())
        hot = np.argsort(-u)[:60]
        topcats.append(gen.sku.iloc[hot]["category"].value_counts().head(3).index.tolist())

    # ---- E4 volatility (lighter worlds) ----
    print("E4 volatility ...", flush=True)
    del panel, fmat, amat, aff; gc.collect()
    rows = []
    for vol in [0.5, 1.0, 1.5]:
        st2, g2, o2, l2, p2 = build_world(volatility=vol, seed=7, n_days=56)
        lm2 = prepare_lines(l2)
        td2, te2 = np.arange(42), np.arange(42, 56)
        f2 = IntradayForecaster().fit(p2, td2); y2 = f2.predict(p2)
        v2 = static_velocity(p2, td2, g2.cfg.n_skus)
        base2, _ = refine_local_search(slot_abc(v2, st2),
                                       train_baskets(o2, lm2, td2, cap=4000),
                                       st2, v2, iters=30000)
        bb2, ob2 = bucket_baskets(o2, lm2, td2, cap=500)
        fm2 = {int(d): forecast_matrix(p2, y2, d, g2.cfg.n_skus, N_BUCKETS)
               for d in te2}
        a = run_policy("s", const(base2), te2, o2, lm2, st2, simcfg)
        sF, rF, _ = dyn_factory(base2, fm2, bb2, ob2, st2)
        b_ = run_policy("d", sF, te2, o2, lm2, st2, simcfg, rF)
        rows.append({"volatility": vol,
                     "static_mean_fulfil": a.mean_fulfil.mean(),
                     "dynamic_mean_fulfil": b_.mean_fulfil.mean(),
                     "improvement_pct": (1 - b_.mean_fulfil.mean()
                                         / a.mean_fulfil.mean()) * 100})
        print(f"  vol {vol}: gain {rows[-1]['improvement_pct']:+.2f}%", flush=True)
        del st2, g2, o2, l2, p2, lm2, fm2, bb2; gc.collect()
    e4 = pd.DataFrame(rows)
    e4.to_csv(RESULTS / "e4_volatility.csv", index=False)

    # ---- dashboard payload ----
    payload = {
        "meta": {"n_skus": n_skus, "n_bins": store.cfg.n_bins,
                 "n_aisles": store.cfg.n_aisles, "n_slots": store.cfg.n_slots,
                 "orders_total": int(len(orders)), "days": N_DAYS,
                 "train_days": TRAIN_DAYS, "test_days": len(te),
                 "sla_seconds": simcfg.sla_seconds, "n_pickers": N_PICKERS,
                 "threshold": THRESHOLD,
                 "ls_start": round(ls["start_tour_m"], 2),
                 "ls_end": round(ls["end_tour_m"], 2)},
        "static_layouts": e0.round(3).to_dict("records"),
        "policies": agg.round(4).to_dict("records"),
        "cadence": e2.round(4).to_dict("records"),
        "pricing": e3.round(4).to_dict("records"),
        "volatility": e4.round(4).to_dict("records"),
        "staffing": e7.round(4).to_dict("records"),
        "forecast": e6.round(4).to_dict("records"),
        "rain": e5.round(4).to_dict("records"),
        "day": dil,
        "aisle_heat_dynamic": heat_dyn,
        "aisle_heat_static": heat_stat,
        "top_categories": topcats,
        "bucket_labels": [f"{(5 + 2*b) % 24:02d}:00" for b in range(N_BUCKETS)],
    }
    (RESULTS / "dashboard_data.json").write_text(json.dumps(payload))
    (DASH / "data.js").write_text("window.SLOTLAB = " + json.dumps(payload) + ";")
    print(f"\nall done in {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
