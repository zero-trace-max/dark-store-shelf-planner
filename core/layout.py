"""
layout.py
---------
Physical model of a quick-commerce dark store.

Geometry (plan view, not to scale):

      back cross-aisle
      +---------------------------------+
      | A0 | A1 | A2 | ...        | A9  |   <- picking aisles (vertical)
      |    |    |    |            |     |
      +---------------------------------+
      front cross-aisle
      [P] packing / dispatch station

A bin is addressed by (aisle, slot, level). Walking distance depends only on
(aisle, slot) because a picker reaches any level from the same floor position;
level affects *handling* time instead (bending / reaching penalty), which is
how it is treated in the warehousing literature.

All distances are in metres, all times in seconds.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field


@dataclass
class StoreConfig:
    """Dimensions of a typical Indian dark store (~2,500 sq ft, ~1,200 SKUs)."""

    n_aisles: int = 10
    n_slots: int = 30          # bay positions along an aisle
    n_levels: int = 4          # shelf levels per bay
    aisle_pitch_m: float = 1.9  # centre-to-centre distance between aisles
    slot_pitch_m: float = 0.42  # length of one bay along the aisle
    front_offset_m: float = 2.5  # packing station to front cross-aisle

    walk_speed_mps: float = 1.15   # brisk indoor walking with a tote
    base_handle_s: float = 3.4     # grab + scan + drop into tote
    level_penalty_s: tuple = (1.6, 0.0, 0.0, 2.4)  # floor, waist, chest, top

    @property
    def n_bins(self) -> int:
        return self.n_aisles * self.n_slots * self.n_levels

    @property
    def aisle_length_m(self) -> float:
        return self.n_slots * self.slot_pitch_m


class DarkStore:
    """Travel-time model + picker routing heuristics for a dark store."""

    def __init__(self, cfg: StoreConfig | None = None):
        self.cfg = cfg or StoreConfig()
        c = self.cfg

        # Bin index -> (aisle, slot, level)
        idx = np.arange(c.n_bins)
        self.bin_aisle = idx // (c.n_slots * c.n_levels)
        self.bin_slot = (idx // c.n_levels) % c.n_slots
        self.bin_level = idx % c.n_levels

        # Distance from the packing station to each bin's floor position,
        # walking along the front cross-aisle then up the aisle.
        self.dist_from_dock = (
            c.front_offset_m
            + self.bin_aisle * c.aisle_pitch_m
            + (self.bin_slot + 0.5) * c.slot_pitch_m
        )

        # Depth into the aisle only (used by the return-routing heuristic)
        self.depth = (self.bin_slot + 0.5) * c.slot_pitch_m

        # Lateral distance from the dock to each aisle mouth
        self.aisle_mouth = c.front_offset_m + np.arange(c.n_aisles) * c.aisle_pitch_m

        self.handle_s = c.base_handle_s + np.array(
            [c.level_penalty_s[l] for l in self.bin_level]
        )

    # ------------------------------------------------------------------ #
    # Routing
    # ------------------------------------------------------------------ #
    def tour_distance(self, bins: np.ndarray) -> float:
        """
        Return-heuristic tour length for a set of bins.

        The picker walks along the front cross-aisle, enters each aisle that
        contains at least one pick, walks to the deepest pick in that aisle,
        returns to the aisle mouth, and finally comes back to the dock.
        This is the standard heuristic for small facilities with few picks per
        tour (Roodbergen & De Koster); S-shape only wins when picks per aisle
        are dense, which is not the case in a dark store where a basket
        averages 6-9 lines across 1,200 SKUs.
        """
        if len(bins) == 0:
            return 0.0

        aisles = self.bin_aisle[bins]
        depths = self.depth[bins]

        visited = np.unique(aisles)
        # Lateral travel: out to the furthest aisle used and back.
        lateral = 2.0 * self.aisle_mouth[visited.max()]

        # Vertical travel: into and out of each visited aisle.
        vertical = 0.0
        for a in visited:
            vertical += 2.0 * depths[aisles == a].max()

        return lateral + vertical

    def tour_time(self, bins: np.ndarray) -> float:
        """Total pick-tour seconds: walking + per-line handling."""
        if len(bins) == 0:
            return 0.0
        walk = self.tour_distance(bins) / self.cfg.walk_speed_mps
        handle = float(self.handle_s[bins].sum())
        return walk + handle

    # ------------------------------------------------------------------ #
    # Slotting support
    # ------------------------------------------------------------------ #
    def batch_tour_distance(self, bin_mat: np.ndarray,
                            mask: np.ndarray) -> np.ndarray:
        """
        Return-routing tour length for many baskets at once.

        `bin_mat` is (n_baskets, max_lines) of bin indices, right-padded, and
        `mask` marks the real entries. Vectorising this is what makes exact
        objective local search and full-day simulation affordable: the scalar
        version spends nearly all its time in numpy call overhead on
        seven-element arrays.
        """
        A = np.where(mask, self.bin_aisle[bin_mat], -1)
        D = np.where(mask, self.depth[bin_mat], 0.0)
        lateral = 2.0 * self.aisle_mouth[A.max(axis=1)]
        vert = np.zeros(bin_mat.shape[0])
        for a in range(self.cfg.n_aisles):
            m = A == a
            vert += 2.0 * np.where(m.any(axis=1),
                                   np.where(m, D, 0.0).max(axis=1), 0.0)
        return lateral + vert

    def batch_tour_time(self, bin_mat: np.ndarray,
                        mask: np.ndarray) -> np.ndarray:
        walk = self.batch_tour_distance(bin_mat, mask) / self.cfg.walk_speed_mps
        handle = np.where(mask, self.handle_s[bin_mat], 0.0).sum(axis=1)
        return walk + handle

    def bin_cost(self) -> np.ndarray:
        """
        Single-pick round-trip cost of every bin, in seconds.

        This is the scalar used to rank bins as 'good' (near the dock, at
        waist height) or 'bad' (far aisle, floor or top level). Slotting
        policies assign high-velocity SKUs to low-cost bins.
        """
        walk = 2.0 * self.dist_from_dock / self.cfg.walk_speed_mps
        return walk + self.handle_s

    def bin_rank(self) -> np.ndarray:
        """Bin indices ordered from cheapest to most expensive."""
        return np.argsort(self.bin_cost(), kind="stable")

    def reslot_move_cost(self, bin_a: int, bin_b: int) -> float:
        """
        Seconds of associate labour to swap the contents of two bins.

        A swap means: walk to A, lift stock out, walk to B, swap, walk back.
        Modelled as travel between the two positions plus a fixed double
        handling charge. This is the cost that intraday re-slotting has to
        earn back, and the term that the static-slotting literature omits.
        """
        c = self.cfg
        lateral = abs(self.bin_aisle[bin_a] - self.bin_aisle[bin_b]) * c.aisle_pitch_m
        vertical = abs(self.depth[bin_a] - self.depth[bin_b])
        travel = (lateral + vertical + 0.5 * (self.dist_from_dock[bin_a]
                                              + self.dist_from_dock[bin_b]))
        return travel / c.walk_speed_mps + 2.0 * (self.handle_s[bin_a]
                                                  + self.handle_s[bin_b])


if __name__ == "__main__":
    store = DarkStore()
    print(f"bins={store.cfg.n_bins}  aisle length={store.cfg.aisle_length_m:.1f} m")
    cost = store.bin_cost()
    print(f"best bin {cost.min():.1f}s  worst bin {cost.max():.1f}s  "
          f"spread {cost.max() - cost.min():.1f}s")
    rng = np.random.default_rng(0)
    basket = rng.choice(store.cfg.n_bins, size=7, replace=False)
    print(f"sample 7-line tour: {store.tour_time(basket):.1f}s")
