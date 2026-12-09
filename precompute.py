"""Build the small data bundle the web app needs (layouts, test-day orders, dynamic schedules).
Run once: python precompute.py  (~10 min). Uses the same seeds and settings as core/experiments.py."""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent / "core"))
from experiments import (build_world, static_velocity, train_baskets, bucket_baskets, dyn_factory,
                         TRAIN_DAYS, N_DAYS, N_BUCKETS)
from forecast import IntradayForecaster, forecast_matrix
from slotting import cooccurrence, slot_random, slot_abc, slot_abc_affinity, refine_local_search
from simulator import prepare_lines

OUT = Path(__file__).parent / "data"; OUT.mkdir(exist_ok=True)
t0 = time.time()
store, gen, orders, lines, panel = build_world()
n = gen.cfg.n_skus; lines_map = prepare_lines(lines)
td = np.arange(TRAIN_DAYS); te = np.arange(TRAIN_DAYS, N_DAYS)
vel = static_velocity(panel, td, n); tb = train_baskets(orders, lines_map, td)
tr_ids = set(orders[orders["day"].isin(td)]["order_id"])
aff = cooccurrence(lines[lines["order_id"].isin(tr_ids)], n)
lay = {"random": slot_random(n, store, seed=3), "abc": slot_abc(vel, store),
       "affinity": slot_abc_affinity(vel, aff, store, n_clusters=13)}
lay["local_search"], ls = refine_local_search(lay["abc"], tb, store, vel, iters=60000)
print("layouts", time.time() - t0, ls["start_tour_m"], ls["end_tour_m"], flush=True)

fc = IntradayForecaster().fit(panel, td); yhat = fc.predict(panel)
bb, ob = bucket_baskets(orders, lines_map, td)
fmat = {int(d): forecast_matrix(panel, yhat, d, n, N_BUCKETS) for d in te}
dS, dR, dC = dyn_factory(lay["local_search"], fmat, bb, ob, store)
sched, rsec, moves = [], [], []
for d in te:
    s = dS(d); sched.append(np.stack(s).astype(np.int16)); rsec.append(np.asarray(dR(d), float))
    moves.append(dC[int(d)][2]["total_moves"])
    print("day", d, dC[int(d)][2]["total_moves"], round(time.time() - t0), flush=True)

# demand by hour x category over the training period (rotation chart)
o = orders[orders.day.isin(td)][["order_id", "hour", "bucket"]]
li = lines.merge(o, on="order_id")
li = li.merge(gen.sku[["sku_id", "category"]], on="sku_id")
hc = li.groupby(["hour", "category"]).size().unstack(fill_value=0) / len(td)
hc.to_csv(OUT / "hour_category.csv")
# top-100 per 2h window (training) for the overlap matrix
dem = li.rename(columns={"bucket": "b"})
top = np.zeros((N_BUCKETS, 100), int)
for b in range(N_BUCKETS):
    c = dem[dem.b == b].groupby("sku_id").size().sort_values(ascending=False)
    top[b] = c.index[:100].to_numpy()

test_orders = orders[orders.day.isin(te)].copy()
tl = lines[lines.order_id.isin(set(test_orders.order_id))]
np.savez_compressed(OUT / "bundle.npz",
    random=lay["random"], abc=lay["abc"], affinity=lay["affinity"], local_search=lay["local_search"],
    velocity=vel, category=gen.sku["category"].astype("category").cat.codes.to_numpy(),
    categories=np.array(gen.sku["category"].astype("category").cat.categories),
    bin_cost=store.bin_cost(), sched=np.stack(sched), rsec=np.stack(rsec), moves=np.array(moves),
    test_days=te, top100=top,
    o_id=test_orders.order_id.to_numpy(), o_day=test_orders.day.to_numpy(), o_t=test_orders.t_sec.to_numpy(),
    o_bucket=test_orders.bucket.to_numpy(), o_rain=test_orders.raining.to_numpy(),
    l_order=tl.order_id.to_numpy(), l_sku=tl.sku_id.to_numpy())
print("done", time.time() - t0)
