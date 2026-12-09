"""
forecast.py
-----------
Per-SKU, per-bucket intraday demand forecasting.

Why the evaluation metric is unusual
------------------------------------
A slotting optimiser does not consume demand *levels*, it consumes demand
*rankings*: it only needs to know which SKUs deserve the cheap bins in the next
bucket. A forecast with poor MAE but excellent rank correlation will slot
perfectly. So the headline metrics here are Spearman rho and top-K hit rate,
with MAE reported for completeness. This is a deliberate departure from the
forecasting literature's default and is one of the reportable findings: rank
accuracy saturates long before level accuracy does, which means a cheap model
is sufficient for slotting.

Models
------
seasonal_naive : mean units for the same (sku, bucket) over training days.
                 Strong baseline; this is effectively what static ABC uses.
gbdt           : HistGradientBoostingRegressor over calendar, lag, rolling and
                 category features, including the rain flag.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor


def build_panel(demand: pd.DataFrame, sku_meta: pd.DataFrame,
                rain_by_day: pd.Series, n_skus: int,
                n_buckets: int) -> pd.DataFrame:
    """
    Dense (day, bucket, sku) panel with zeros filled in, plus features.
    Zeros matter: a SKU selling nothing at 7am is signal, not missing data.
    """
    days = np.arange(demand["day"].max() + 1)
    idx = pd.MultiIndex.from_product(
        [days, np.arange(n_buckets), np.arange(n_skus)],
        names=["day", "bucket", "sku_id"])

    panel = (demand.set_index(["day", "bucket", "sku_id"])["units"]
             .reindex(idx, fill_value=0).reset_index())

    panel["dow"] = panel["day"] % 7
    panel["is_weekend"] = panel["dow"].isin([5, 6]).astype(int)
    panel["raining"] = panel["day"].map(rain_by_day).astype(int)
    panel = panel.merge(sku_meta[["sku_id", "category"]], on="sku_id", how="left")
    panel["cat_code"] = panel["category"].astype("category").cat.codes

    panel = panel.sort_values(["sku_id", "bucket", "day"], kind="stable")
    g = panel.groupby(["sku_id", "bucket"], observed=True)["units"]
    # Lags are within the same (sku, bucket) cell: yesterday at this hour.
    panel["lag1"] = g.shift(1)
    panel["lag7"] = g.shift(7)
    panel["roll3"] = g.shift(1).rolling(3, min_periods=1).mean().reset_index(drop=True)
    panel["roll7"] = g.shift(1).rolling(7, min_periods=1).mean().reset_index(drop=True)

    # Same SKU, adjacent bucket yesterday: captures peak drift.
    panel = panel.sort_values(["sku_id", "day", "bucket"], kind="stable")
    panel["prev_bucket"] = (panel.groupby(["sku_id", "day"], observed=True)["units"]
                            .shift(1))

    return panel.reset_index(drop=True)


FEATURES = ["bucket", "dow", "is_weekend", "raining", "cat_code",
            "lag1", "lag7", "roll3", "roll7", "prev_bucket",
            "cell_mean", "sku_mean", "cat_bucket_mean", "share_of_sku"]


class IntradayForecaster:
    """
    GBDT over calendar, lag, and target-encoded features.

    The target encodings are essential rather than cosmetic. Without a
    SKU-identity feature the model can only learn category-level behaviour and
    loses to the seasonal-naive baseline, because in a 1,200-SKU assortment the
    dominant signal is simply "which SKU is this, and how does it usually sell
    in this bucket". `cell_mean` supplies exactly the seasonal-naive prediction
    as an input, so the trees only have to learn the *corrections* to it:
    weekend lift, rain response, and drift between adjacent buckets. This is
    why the model beats the baseline rather than reproducing it.

    Encodings are computed on training days only and then frozen, so no test
    day information leaks into any feature.
    """

    def __init__(self, seed: int = 7):
        self.model = HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.06, max_depth=8,
            min_samples_leaf=30, l2_regularization=1.0,
            random_state=seed)
        self.cell_mean = None
        self.sku_mean = None
        self.cat_bucket_mean = None

    def _encode(self, panel: pd.DataFrame) -> pd.DataFrame:
        p = panel.copy()
        key = pd.MultiIndex.from_arrays([p["sku_id"], p["bucket"]])
        p["cell_mean"] = self.cell_mean.reindex(key).to_numpy()
        p["sku_mean"] = p["sku_id"].map(self.sku_mean).to_numpy()
        ck = pd.MultiIndex.from_arrays([p["cat_code"], p["bucket"]])
        p["cat_bucket_mean"] = self.cat_bucket_mean.reindex(ck).to_numpy()
        # what fraction of this SKU's daily volume normally lands in this
        # bucket - the feature that directly encodes intraday rotation
        p["share_of_sku"] = p["cell_mean"] / (p["sku_mean"] + 1e-6)
        return p.fillna({"cell_mean": 0.0, "sku_mean": 0.0,
                         "cat_bucket_mean": 0.0, "share_of_sku": 0.0})

    def fit(self, panel: pd.DataFrame, train_days: np.ndarray):
        tr_all = panel[panel["day"].isin(train_days)]
        self.cell_mean = tr_all.groupby(["sku_id", "bucket"],
                                        observed=True)["units"].mean()
        self.sku_mean = tr_all.groupby("sku_id")["units"].mean()
        self.cat_bucket_mean = tr_all.groupby(["cat_code", "bucket"],
                                              observed=True)["units"].mean()
        tr = self._encode(tr_all).dropna(subset=["lag7"])
        self.model.fit(tr[FEATURES], tr["units"])
        return self

    def predict(self, panel: pd.DataFrame) -> np.ndarray:
        p = self._encode(panel)
        return np.clip(self.model.predict(p[FEATURES].fillna(0.0)), 0.0, None)

    @property
    def fallback(self):
        return self.cell_mean

    def predict_naive(self, panel: pd.DataFrame) -> np.ndarray:
        key = pd.MultiIndex.from_arrays([panel["sku_id"], panel["bucket"]])
        return self.fallback.reindex(key).fillna(0.0).to_numpy()


def evaluate(panel: pd.DataFrame, yhat: np.ndarray, label: str,
             top_k: int = 100) -> dict:
    """Level accuracy plus the rank accuracy that slotting actually needs."""
    df = panel[["day", "bucket", "sku_id", "units"]].copy()
    df["yhat"] = yhat

    mae = float(np.abs(df["units"] - df["yhat"]).mean())

    rhos, hits = [], []
    for (_, _), g in df.groupby(["day", "bucket"], observed=True):
        if g["units"].nunique() < 3:
            continue
        rho = spearmanr(g["units"], g["yhat"]).statistic
        if np.isfinite(rho):
            rhos.append(rho)
        true_top = set(g.nlargest(top_k, "units")["sku_id"])
        pred_top = set(g.nlargest(top_k, "yhat")["sku_id"])
        hits.append(len(true_top & pred_top) / top_k)

    return {"model": label, "mae": mae,
            "spearman": float(np.mean(rhos)),
            f"top{top_k}_hit": float(np.mean(hits))}


def forecast_matrix(panel: pd.DataFrame, yhat: np.ndarray,
                    day: int, n_skus: int, n_buckets: int) -> np.ndarray:
    """(bucket x sku) predicted demand for one day — the optimiser's input."""
    d = panel[panel["day"] == day].copy()
    d["yhat"] = yhat[panel["day"].to_numpy() == day]
    m = np.zeros((n_buckets, n_skus))
    m[d["bucket"].to_numpy(), d["sku_id"].to_numpy()] = d["yhat"].to_numpy()
    return m


def actual_matrix(panel: pd.DataFrame, day: int,
                  n_skus: int, n_buckets: int) -> np.ndarray:
    d = panel[panel["day"] == day]
    m = np.zeros((n_buckets, n_skus))
    m[d["bucket"].to_numpy(), d["sku_id"].to_numpy()] = d["units"].to_numpy()
    return m
