"""
demand.py
---------
Order-stream generator for a quick-commerce dark store.

Design intent
-------------
The research question is whether *intraday* demand rotation is large enough to
justify re-slotting shelves during the day. A demand generator that only varies
total volume by hour would beg that question. So demand here is built from
shopping *missions* whose category mixes are genuinely different from each
other and which peak at different hours:

    05:00-09:00  breakfast run      -> dairy, bread, eggs, tea/coffee
    11:00-15:00  lunch / top-up     -> ready meals, produce, staples
    16:00-20:00  evening snack run  -> chips, namkeen, biscuits, soft drinks
    20:00-23:00  dinner top-up      -> produce, dairy, staples, frozen
    22:00-02:00  late-night craving -> instant noodles, ice cream, confectionery

Because each mission draws from a different category weighting, the *identity*
of the top-100 fastest-moving SKUs rotates across the day even when total order
volume is flat. That rotation is the phenomenon the optimiser exploits.

Rain is modelled explicitly because it is the dominant demand shock in Indian
quick commerce: volume surges and the mix tilts toward comfort food while
frozen desserts fall.

Replacing this with real data
-----------------------------
`load_instacart()` accepts the public Instacart Market Basket dataset
(orders.csv + order_products__prior.csv) and returns the same schema, so the
whole pipeline runs unchanged on real baskets with real `order_hour_of_day`
and real co-purchase structure. Synthetic mode exists so the project is
reproducible offline and so demand volatility can be swept as an experimental
factor, which real data does not permit.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass

# ---------------------------------------------------------------------- #
# Assortment
# ---------------------------------------------------------------------- #
# (category, share of the 1,200-SKU assortment)
CATEGORIES = [
    ("dairy",           0.09),
    ("bakery_eggs",     0.06),
    ("beverages_hot",   0.05),
    ("fresh_produce",   0.11),
    ("staples",         0.13),
    ("snacks",          0.12),
    ("beverages_cold",  0.08),
    ("ready_meals",     0.06),
    ("instant_food",    0.05),
    ("frozen_dessert",  0.04),
    ("confectionery",   0.05),
    ("personal_care",   0.09),
    ("home_care",       0.07),
]

# Mission -> category weighting. Rows sum to 1 after normalisation.
MISSIONS = {
    "breakfast": {
        "dairy": 0.30, "bakery_eggs": 0.26, "beverages_hot": 0.18,
        "fresh_produce": 0.10, "staples": 0.08, "snacks": 0.04,
        "personal_care": 0.04,
    },
    "lunch_topup": {
        "ready_meals": 0.22, "fresh_produce": 0.22, "staples": 0.20,
        "dairy": 0.10, "beverages_cold": 0.10, "home_care": 0.08,
        "personal_care": 0.08,
    },
    "evening_snack": {
        "snacks": 0.34, "beverages_cold": 0.22, "confectionery": 0.16,
        "instant_food": 0.10, "bakery_eggs": 0.08, "dairy": 0.06,
        "beverages_hot": 0.04,
    },
    "dinner_topup": {
        "fresh_produce": 0.26, "staples": 0.22, "dairy": 0.16,
        "ready_meals": 0.14, "bakery_eggs": 0.08, "home_care": 0.08,
        "beverages_cold": 0.06,
    },
    "late_night": {
        "instant_food": 0.30, "frozen_dessert": 0.22, "confectionery": 0.18,
        "snacks": 0.16, "beverages_cold": 0.10, "dairy": 0.04,
    },
    "essentials": {
        "personal_care": 0.34, "home_care": 0.30, "staples": 0.16,
        "dairy": 0.08, "fresh_produce": 0.06, "bakery_eggs": 0.06,
    },
}

# Mission intensity by hour (index 0 == 05:00, store open 05:00-02:00).
OPEN_HOUR, CLOSE_HOUR = 5, 26          # 26 == 02:00 next day
HOURS = np.arange(OPEN_HOUR, CLOSE_HOUR)

def _bell(centre: float, width: float, peak: float) -> np.ndarray:
    return peak * np.exp(-0.5 * ((HOURS - centre) / width) ** 2)

MISSION_PROFILE = {
    "breakfast":     _bell(7.6, 1.5, 1.00),
    "lunch_topup":   _bell(12.8, 1.7, 0.72),
    "evening_snack": _bell(18.4, 1.9, 1.15),
    "dinner_topup":  _bell(21.2, 1.6, 0.95),
    "late_night":    _bell(24.0, 1.8, 0.62),
    "essentials":    np.full(len(HOURS), 0.22),
}

# Rain multiplier per mission, and rain effect on total volume.
RAIN_MISSION_MULT = {
    "breakfast": 1.10, "lunch_topup": 1.35, "evening_snack": 1.55,
    "dinner_topup": 1.40, "late_night": 1.30, "essentials": 1.15,
}
RAIN_CATEGORY_MULT = {
    "instant_food": 1.9, "beverages_hot": 1.7, "snacks": 1.4,
    "ready_meals": 1.3, "frozen_dessert": 0.45, "beverages_cold": 0.7,
}


@dataclass
class DemandConfig:
    n_skus: int = 1200
    n_days: int = 28
    orders_per_day: int = 900        # ~45 orders/hour at peak, a busy dark store
    basket_mean_lines: float = 6.8
    zipf_alpha: float = 0.95         # within-category popularity skew
    rain_prob: float = 0.18          # monsoon-ish
    volatility: float = 1.0          # scales how sharply missions peak
    seed: int = 7


class DemandGenerator:
    def __init__(self, cfg: DemandConfig | None = None):
        self.cfg = cfg or DemandConfig()
        self.rng = np.random.default_rng(self.cfg.seed)
        self._build_assortment()

    # ------------------------------------------------------------------ #
    def _build_assortment(self):
        cfg = self.cfg
        names, cats = [], []
        shares = np.array([s for _, s in CATEGORIES])
        shares = shares / shares.sum()
        counts = np.round(shares * cfg.n_skus).astype(int)
        counts[-1] += cfg.n_skus - counts.sum()

        for (cat, _), n in zip(CATEGORIES, counts):
            for i in range(n):
                names.append(f"{cat}_{i:03d}")
                cats.append(cat)

        self.sku = pd.DataFrame({"sku_id": np.arange(cfg.n_sk_us if False else cfg.n_skus),
                                 "name": names, "category": cats})

        # Within-category Zipf popularity, so every category has its own
        # head and tail rather than one global popularity ranking.
        pop = np.zeros(cfg.n_skus)
        for cat in self.sku["category"].unique():
            m = (self.sku["category"] == cat).to_numpy()
            k = np.arange(1, m.sum() + 1)
            w = 1.0 / k ** cfg.zipf_alpha
            self.rng.shuffle(w)
            pop[m] = w / w.sum()
        self.sku["popularity"] = pop

        self.cat_index = {
            cat: np.where((self.sku["category"] == cat).to_numpy())[0]
            for cat in self.sku["category"].unique()
        }
        self.cat_pop = {
            cat: pop[idx] / pop[idx].sum() for cat, idx in self.cat_index.items()
        }

    # ------------------------------------------------------------------ #
    def _hour_mission_weights(self, hour: int, raining: bool) -> np.ndarray:
        v = self.cfg.volatility
        h = hour - OPEN_HOUR
        w = np.array([
            # volatility sharpens peaks around each mission's own mean level
            MISSION_PROFILE[m][h] ** v for m in MISSIONS
        ], dtype=float)
        if raining:
            w = w * np.array([RAIN_MISSION_MULT[m] for m in MISSIONS])
        return w

    def _draw_basket(self, mission: str, raining: bool) -> np.ndarray:
        cfg = self.cfg
        weights = dict(MISSIONS[mission])
        if raining:
            for cat, mult in RAIN_CATEGORY_MULT.items():
                if cat in weights:
                    weights[cat] *= mult
        cats = list(weights)
        p = np.array([weights[c] for c in cats], dtype=float)
        p /= p.sum()

        n_lines = max(1, self.rng.poisson(cfg.basket_mean_lines - 1) + 1)
        picked_cats = self.rng.choice(cats, size=n_lines, p=p)

        items = []
        for c in picked_cats:
            idx = self.cat_index[c]
            items.append(self.rng.choice(idx, p=self.cat_pop[c]))
        return np.unique(np.array(items, dtype=int))

    # ------------------------------------------------------------------ #
    def generate(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Returns
        -------
        orders : one row per order  [day, hour, minute, t_sec, mission, raining, n_lines]
        lines  : one row per order line [order_id, sku_id]
        """
        cfg = self.cfg
        mission_names = list(MISSIONS)
        order_rows, line_rows = [], []
        oid = 0

        for day in range(cfg.n_days):
            raining = self.rng.random() < cfg.rain_prob
            day_scale = cfg.orders_per_day * (1.35 if raining else 1.0)
            # weekend lift
            if day % 7 in (5, 6):
                day_scale *= 1.18

            hourly = np.array([self._hour_mission_weights(h, raining).sum()
                               for h in HOURS])
            hourly = hourly / hourly.sum() * day_scale

            for hi, hour in enumerate(HOURS):
                n_orders = self.rng.poisson(hourly[hi])
                if n_orders == 0:
                    continue
                mw = self._hour_mission_weights(hour, raining)
                mw = mw / mw.sum()
                missions = self.rng.choice(mission_names, size=n_orders, p=mw)
                minutes = np.sort(self.rng.uniform(0, 60, n_orders))

                for mission, minute in zip(missions, minutes):
                    items = self._draw_basket(mission, raining)
                    t_sec = (hour - OPEN_HOUR) * 3600 + minute * 60
                    order_rows.append((oid, day, hour % 24, minute, t_sec,
                                       mission, raining, len(items)))
                    for s in items:
                        line_rows.append((oid, int(s)))
                    oid += 1

        orders = pd.DataFrame(order_rows, columns=[
            "order_id", "day", "hour", "minute", "t_sec",
            "mission", "raining", "n_lines"])
        lines = pd.DataFrame(line_rows, columns=["order_id", "sku_id"])
        return orders, lines

    # ------------------------------------------------------------------ #
    @staticmethod
    def bucketise(orders: pd.DataFrame, bucket_hours: int = 2) -> pd.Series:
        """Map each order to an intraday bucket index (0 = store opening)."""
        h = orders["hour"].to_numpy()
        h = np.where(h < OPEN_HOUR, h + 24, h)      # 00:00,01:00 -> 24,25
        return pd.Series((h - OPEN_HOUR) // bucket_hours, index=orders.index)

    @staticmethod
    def sku_bucket_demand(orders: pd.DataFrame, lines: pd.DataFrame,
                          n_skus: int, bucket_hours: int = 2) -> pd.DataFrame:
        """Long table: day x bucket x sku -> units picked."""
        o = orders[["order_id", "day"]].copy()
        o["bucket"] = DemandGenerator.bucketise(orders, bucket_hours).to_numpy()
        m = lines.merge(o, on="order_id", how="left")
        g = (m.groupby(["day", "bucket", "sku_id"], observed=True)
               .size().rename("units").reset_index())
        return g


def load_instacart(orders_csv: str, products_csv: str,
                   n_skus: int = 1200) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Drop-in replacement for DemandGenerator.generate() using the public
    Instacart Market Basket dataset. Keeps the top `n_skus` products by
    frequency and returns the same (orders, lines) schema.

    Not exercised in the offline experiments in this repo, but included so the
    pipeline can be re-run on real baskets without touching any other module.
    """
    orders = pd.read_csv(orders_csv)
    prior = pd.read_csv(products_csv)
    top = prior["product_id"].value_counts().head(n_skus).index
    prior = prior[prior["product_id"].isin(top)]
    remap = {p: i for i, p in enumerate(top)}

    keep = orders[orders["order_id"].isin(prior["order_id"].unique())].copy()
    keep = keep.rename(columns={"order_hour_of_day": "hour",
                                "order_dow": "day"})
    keep["minute"] = np.random.default_rng(0).uniform(0, 60, len(keep))
    keep["t_sec"] = ((keep["hour"] - OPEN_HOUR) % 24) * 3600 + keep["minute"] * 60
    keep["mission"] = "instacart"
    keep["raining"] = False
    lines = prior[["order_id", "product_id"]].copy()
    lines["sku_id"] = lines["product_id"].map(remap)
    keep["n_lines"] = keep["order_id"].map(lines.groupby("order_id").size())
    cols = ["order_id", "day", "hour", "minute", "t_sec",
            "mission", "raining", "n_lines"]
    return keep[cols].reset_index(drop=True), lines[["order_id", "sku_id"]]


if __name__ == "__main__":
    gen = DemandGenerator()
    orders, lines = gen.generate()
    print(f"{len(orders):,} orders  {len(lines):,} lines  "
          f"mean basket {orders.n_lines.mean():.2f}")
    print("\norders by hour:")
    print(orders.groupby("hour").size().sort_index().to_string())

    # Does the top-100 SKU set actually rotate across the day?
    d = DemandGenerator.sku_bucket_demand(orders, lines, gen.cfg.n_skus)
    tops = {}
    for b, grp in d.groupby("bucket"):
        tops[b] = set(grp.groupby("sku_id")["units"].sum()
                      .nlargest(100).index.tolist())
    print("\ntop-100 SKU overlap between buckets (Jaccard):")
    ks = sorted(tops)
    for a in ks:
        row = [f"{len(tops[a] & tops[b]) / len(tops[a] | tops[b]):.2f}" for b in ks]
        print(f"  b{a}: " + " ".join(row))
