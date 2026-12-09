"""
slotting.py
-----------
Storage location assignment policies for a dark store.

An assignment is a permutation `slot[sku] -> bin`. Bins have heterogeneous
single-pick costs (layout.bin_cost): near the dock at waist height is cheap,
far aisle at floor level is expensive.

Policy ladder
-------------
random          Lower bound, no information used.
abc             Classic velocity slotting: fastest SKU into cheapest bin.
abc_affinity    Classic + co-purchase clustering into contiguous bin blocks.
                Reported as a NEGATIVE result: it loses to plain ABC in a dark
                store, because aisle pitch (1.9 m) is far smaller than aisle
                depth (12.6 m), so consolidating a basket into one aisle costs
                more depth travel than it saves in lateral travel. This is the
                opposite of the large-DC finding and is specific to the dark
                store form factor.
abc_local       ABC refined by local search on the TRUE multi-line tour
                objective. Finds affinity structure implicitly and beats
                explicit clustering by a wide margin. This is the strong static
                baseline the dynamic policy must improve on.
dynamic         The contribution. Re-slots every bucket from a demand forecast,
                executing only swaps whose expected pick-time saving exceeds
                the associate labour the move consumes.

Optimise / evaluate split
-------------------------
`reslot` scores candidate swaps on the additive surrogate
sum_s d[s]*bin_cost[slot[s]] (the standard single-command approximation), which
keeps the online step O(n log n). The simulator then scores the resulting
assignment with the exact multi-line return-routing tour. Optimising a
surrogate and evaluating exactly is deliberate and reported as such.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from sklearn.cluster import AgglomerativeClustering

from layout import DarkStore


# ---------------------------------------------------------------------- #
# Affinity
# ---------------------------------------------------------------------- #
def cooccurrence(lines, n_skus: int) -> np.ndarray:
    """Cosine-normalised co-purchase matrix."""
    C = np.zeros((n_skus, n_skus), dtype=np.float32)
    for _, v in lines.groupby("order_id")["sku_id"]:
        it = np.unique(v.to_numpy().astype(int))
        if len(it) > 1:
            C[np.ix_(it, it)] += 1.0
    freq = np.diag(C).copy()
    np.fill_diagonal(C, 0.0)
    return C / (np.sqrt(np.outer(freq, freq)) + 1e-9)


# ---------------------------------------------------------------------- #
# Static policies
# ---------------------------------------------------------------------- #
def slot_random(n_skus: int, store: DarkStore, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).permutation(store.cfg.n_bins)[:n_skus]


def slot_abc(velocity: np.ndarray, store: DarkStore) -> np.ndarray:
    n = len(velocity)
    order = np.argsort(-velocity, kind="stable")
    slot = np.empty(n, dtype=int)
    slot[order] = store.bin_rank()[:n]
    return slot


def slot_abc_affinity(velocity: np.ndarray, affinity: np.ndarray,
                      store: DarkStore, n_clusters: int = 13) -> np.ndarray:
    """Cluster co-ordered SKUs into contiguous bands of the cost ranking."""
    n = len(velocity)
    dist = 1.0 - affinity / (affinity.max() + 1e-9)
    np.fill_diagonal(dist, 0.0)
    labels = AgglomerativeClustering(
        n_clusters=n_clusters, metric="precomputed", linkage="average"
    ).fit_predict(dist)

    sizes = np.maximum(1, np.bincount(labels, minlength=n_clusters))
    density = np.array([velocity[labels == c].sum() for c in range(n_clusters)]) / sizes

    ranked = store.bin_rank()[:n]
    slot = np.empty(n, dtype=int)
    cur = 0
    for c in np.argsort(-density):
        m = np.where(labels == c)[0]
        m = m[np.argsort(-velocity[m])]
        slot[m] = ranked[cur:cur + len(m)]
        cur += len(m)
    return slot


# ---------------------------------------------------------------------- #
# Local search on the true tour objective
# ---------------------------------------------------------------------- #
def pad_baskets(baskets: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Right-pad variable-length baskets into a matrix plus a validity mask."""
    L = max(len(b) for b in baskets)
    B = np.zeros((len(baskets), L), dtype=int)
    M = np.zeros((len(baskets), L), dtype=bool)
    for i, b in enumerate(baskets):
        B[i, :len(b)] = b
        M[i, :len(b)] = True
    return B, M


def refine_local_search(slot: np.ndarray, baskets: list[np.ndarray],
                        store: DarkStore, velocity: np.ndarray,
                        iters: int = 60000, pool: int = 600,
                        seed: int = 1) -> tuple[np.ndarray, dict]:
    """
    First-improvement pairwise swap local search scored on the EXACT
    multi-line return-routing tour, evaluated incrementally and in batch.

    Swapping two SKUs only changes baskets that contain one of them, so a
    proposal costs O(affected baskets) rather than O(all baskets), and those
    affected baskets are scored in a single vectorised call. Together this is
    what makes exact-objective search affordable at 1,200 SKUs.

    The important consequence: affinity never has to be modelled explicitly.
    Co-purchase structure is whatever the tour objective rewards, and the
    search finds it. The explicit-clustering policy above exists only to
    demonstrate that it does worse.
    """
    slot = slot.copy()
    n = len(slot)
    B, M = pad_baskets(baskets)

    index = [[] for _ in range(n)]
    for bi, b in enumerate(baskets):
        for sk in b:
            index[sk].append(bi)
    index = [np.asarray(x, dtype=int) for x in index]

    cur = store.batch_tour_distance(slot[B], M)
    start = float(cur.mean())

    rng = np.random.default_rng(seed)
    hot = np.argsort(-velocity)[:pool]
    accepted = 0
    trace = []

    for it in range(iters):
        i, j = rng.choice(hot, 2, replace=False)
        aff = np.union1d(index[i], index[j])
        if aff.size == 0:
            continue
        slot[i], slot[j] = slot[j], slot[i]
        new = store.batch_tour_distance(slot[B[aff]], M[aff])
        if new.sum() < cur[aff].sum():
            cur[aff] = new
            accepted += 1
        else:
            slot[i], slot[j] = slot[j], slot[i]
        if it % 5000 == 0:
            trace.append(float(cur.mean()))

    return slot, {"start_tour_m": start, "end_tour_m": float(cur.mean()),
                  "accepted": accepted, "iters": iters, "trace": trace}


# ---------------------------------------------------------------------- #
# Dynamic intraday policy
# ---------------------------------------------------------------------- #
@dataclass
class ReslotResult:
    slot: np.ndarray
    n_moves: int
    move_seconds: float
    expected_saving: float


def reslot(slot: np.ndarray, demand_ahead: np.ndarray, store: DarkStore,
           move_budget: int = 120, threshold: float = 1.0,
           candidate_depth: int = 400) -> ReslotResult:
    """
    Greedy profitable-swap re-slotting.

    Pairs a SKU that is hot in the coming horizon but sitting in an expensive
    bin against a SKU that is cold but occupying a cheap bin, and swaps them
    only when

        (d_hot - d_cold) * (cost_hot_bin - cost_cold_bin)  >=  threshold * move_cost

    Pairing rather than reassigning to absolute rank positions matters: it
    leaves the locally-optimised static layout intact everywhere the forecast
    does not demand a change, so the dynamic policy inherits the static gains
    instead of overwriting them.

    Parameters
    ----------
    demand_ahead : expected units per SKU over the horizon this re-slot serves.
                   Looking beyond one bucket is what stops the policy thrashing.
    move_budget  : maximum swaps, i.e. the associate labour the store will spend.
    threshold    : 1.0 is break-even; >1 demands a margin before moving.
    """
    slot = slot.copy()
    bin_cost = store.bin_cost()
    my_cost = bin_cost[slot]

    hot_order = np.argsort(-demand_ahead, kind="stable")[:candidate_depth]
    # SKUs ordered by how good a bin they currently occupy (best first)
    by_bin = np.argsort(my_cost, kind="stable")

    ptr = 0
    moves, move_sec, saving = 0, 0.0, 0.0
    n = len(slot)

    for s in hot_order:
        if moves >= move_budget:
            break
        # advance to the best-binned SKU that is genuinely colder than s
        while ptr < n and (by_bin[ptr] == s
                           or demand_ahead[by_bin[ptr]] >= demand_ahead[s]):
            ptr += 1
        if ptr >= n:
            break
        t = by_bin[ptr]
        if my_cost[t] >= my_cost[s]:
            continue                      # s already has a better bin

        delta = my_cost[s] - my_cost[t]
        gain = (demand_ahead[s] - demand_ahead[t]) * delta
        cost = store.reslot_move_cost(int(slot[s]), int(slot[t]))

        if gain >= threshold * cost:
            slot[s], slot[t] = slot[t], slot[s]
            my_cost[s], my_cost[t] = my_cost[t], my_cost[s]
            moves += 1
            move_sec += cost
            saving += gain
            ptr += 1

    return ReslotResult(slot, moves, move_sec, saving)


def build_dynamic_schedule(initial_slot: np.ndarray,
                           demand_by_bucket: np.ndarray,
                           store: DarkStore,
                           reslot_every: int = 1,
                           horizon: int = 2,
                           move_budget: int = 120,
                           threshold: float = 1.0):
    """
    Assignment in force during each bucket of one day, plus the labour spent.

    reslot_every : re-slot before every k-th bucket. Sweeping this produces the
                   frequency curve that is the central figure of the study.
    """
    n_buckets = demand_by_bucket.shape[0]
    slot = initial_slot.copy()
    schedule, per_bucket_sec = [], np.zeros(n_buckets)
    total_moves = 0

    for b in range(n_buckets):
        if b % reslot_every == 0:
            ahead = demand_by_bucket[b:b + horizon].sum(axis=0)
            r = reslot(slot, ahead, store, move_budget=move_budget,
                       threshold=threshold)
            slot = r.slot
            per_bucket_sec[b] = r.move_seconds
            total_moves += r.n_moves
        schedule.append(slot.copy())

    return schedule, {"total_moves": total_moves,
                      "total_move_seconds": float(per_bucket_sec.sum()),
                      "per_bucket_seconds": per_bucket_sec}


def surrogate_cost(slot, demand, store) -> float:
    return float((demand * store.bin_cost()[slot]).sum())


# ---------------------------------------------------------------------- #
# Dynamic re-slotting on the EXACT tour objective
# ---------------------------------------------------------------------- #
def reslot_exact(slot: np.ndarray, bucket_baskets: list[np.ndarray],
                 store: DarkStore, expected_orders: float,
                 demand_ahead: np.ndarray, move_budget: int = 120,
                 threshold: float = 1.0, iters: int = 4000,
                 pool: int = 400, seed: int = 0) -> ReslotResult:
    """
    Intraday re-slotting scored on the same exact tour objective the static
    local search uses, so the two are directly comparable.

    Why this replaces the surrogate version
    ---------------------------------------
    Scoring candidate swaps on the additive surrogate while the incumbent
    layout was optimised on true multi-line tours is not a fair contest: the
    surrogate cannot see the aisle-sharing structure the local search built, so
    it proposes swaps that look profitable and are not. Every swap here is
    evaluated on real basket geometry.

    `bucket_baskets` are historical baskets drawn from the SAME intraday bucket
    on training days. That is the honest information set: the store knows what
    a 7pm basket usually looks like, but not tonight's orders.

    Accept rule, in seconds of associate labour:

        (metres saved per sample basket) x (expected orders this bucket)
        / walk speed   >=   threshold x move_cost

    so a swap must repay its own handling cost within the bucket it serves.
    """
    slot = slot.copy()
    n = len(slot)
    if len(bucket_baskets) == 0:
        return ReslotResult(slot, 0, 0.0, 0.0)

    B, M = pad_baskets(bucket_baskets)
    cur = store.batch_tour_distance(slot[B], M)
    # propose/validate split: swaps are priced on the even half and must also
    # show a non-negative gain on the odd half. Without this, per-bucket
    # re-search happily harvests sampling noise: it "improves" the sample,
    # degrades real orders, and still bills the labour.
    is_val = (np.arange(len(bucket_baskets)) % 2).astype(bool)

    index = [[] for _ in range(n)]
    for bi, b in enumerate(bucket_baskets):
        for sk in b:
            index[sk].append(bi)
    index = [np.asarray(x, dtype=int) for x in index]

    # metres saved on one sample basket -> seconds saved over the whole bucket
    scale = expected_orders / len(bucket_baskets) / store.cfg.walk_speed_mps

    rng = np.random.default_rng(seed)
    hot = np.argsort(-demand_ahead)[:pool]
    my_cost = store.bin_cost()[slot]
    # partners: SKUs that are cold now but hold good bins
    cold = np.argsort(my_cost + 1e6 * (demand_ahead > 0))[:pool]
    partners = np.unique(np.concatenate([cold, hot]))

    moves, move_sec, saving = 0, 0.0, 0.0

    for _ in range(iters):
        if moves >= move_budget:
            break
        i = hot[rng.integers(len(hot))]
        j = partners[rng.integers(len(partners))]
        if i == j:
            continue
        aff = np.union1d(index[i], index[j])
        if aff.size == 0:
            continue

        cost = store.reslot_move_cost(int(slot[i]), int(slot[j]))
        slot[i], slot[j] = slot[j], slot[i]
        new = store.batch_tour_distance(slot[B[aff]], M[aff])
        av = is_val[aff]
        gain_prop = (cur[aff][~av].sum() - new[~av].sum()) * 2.0 * scale
        gain_val = cur[aff][av].sum() - new[av].sum()
        gain_s = (cur[aff].sum() - new.sum()) * scale

        if gain_prop >= threshold * cost and gain_val > 0.0:
            cur[aff] = new
            moves += 1
            move_sec += cost
            saving += gain_s
        else:
            slot[i], slot[j] = slot[j], slot[i]

    return ReslotResult(slot, moves, move_sec, saving)


def build_dynamic_schedule_exact(initial_slot, baskets_by_bucket,
                                 orders_by_bucket, demand_by_bucket, store,
                                 reslot_every=1, horizon=3, move_budget=60,
                                 threshold=1.0, iters=4000, seed=0,
                                 n_pickers=4, bucket_seconds=7200,
                                 mean_pick_s=105.0, util_cap=0.55):
    """
    Per-bucket assignments using the exact-objective re-slotter, with LULL
    GATING: moves only execute in windows whose expected picker utilisation
    sits below `util_cap`, and they target demand over the NEXT `horizon`
    windows.

    Why gating exists
    -----------------
    Move labour is charged when the moves happen. An ungated optimiser piles
    its moves into the window just before a peak, exactly when the crew can
    least spare the hands: in our ablation (threshold 0.15, no gate) it made
    ~1,000 moves/day and mean fulfilment more than doubled. Gating encodes the
    rule every store operator already knows: rearrange during the lull, harvest
    during the rush. Moves are still individually priced against expected
    pick-time savings via `threshold`.

    The gate uses only forecastable quantities (historical orders per window),
    so no test-day information leaks in.
    """
    n_buckets = demand_by_bucket.shape[0]
    slot = initial_slot.copy()
    schedule, per_bucket_sec = [], np.zeros(n_buckets)
    total_moves = 0
    skipped = 0

    for b in range(n_buckets):
        if b % reslot_every == 0:
            util_b = (orders_by_bucket[b] * mean_pick_s
                      / (n_pickers * bucket_seconds))
            if util_b <= util_cap:
                ahead = demand_by_bucket[b:b + horizon].sum(axis=0)
                bb = baskets_by_bucket.get(b, [])
                exp_orders = float(sum(orders_by_bucket[b:b + horizon]))
                r = reslot_exact(slot, bb, store, exp_orders, ahead,
                                 move_budget=move_budget, threshold=threshold,
                                 iters=iters, seed=seed + b)
                slot = r.slot
                per_bucket_sec[b] = r.move_seconds
                total_moves += r.n_moves
            else:
                skipped += 1
        schedule.append(slot.copy())

    return schedule, {"total_moves": total_moves,
                      "total_move_seconds": float(per_bucket_sec.sum()),
                      "per_bucket_seconds": per_bucket_sec,
                      "gated_windows": skipped}
