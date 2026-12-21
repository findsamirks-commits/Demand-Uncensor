"""Synthetic censored retail panel generator and live CSV ledger loader."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

DEFAULT_SKUS: tuple[str, ...] = (
    "Milk-1L",
    "Curd-400g",
    "Paneer-200g",
    "Bread-400g",
    "Eggs-6pc",
)
DEFAULT_HUBS: tuple[str, ...] = ("Gurgaon-01", "Noida-02", "Bengaluru-03")


def make_panel(
    days: int = 120,
    cover: float = 0.85,
    seed: int = 7,
    skus: Sequence[str] = DEFAULT_SKUS,
    hubs: Sequence[str] = DEFAULT_HUBS,
) -> pd.DataFrame:
    """Generate a synthetic multi-SKU, multi-hub daily ledger with stockout right-censoring.

    Each series draws daily demand D ~ NB(mu_true, r_true) and opening inventory
    I ~ Poisson(cover * mu_true). Recorded sales are min(D, I), and days with D >= I
    are flagged as stockouts (right-censored at I).
    """
    rng = np.random.default_rng(int(seed))
    sku_list = list(skus)
    hub_list = list(hubs)

    base_means = np.linspace(12.0, 34.0, len(sku_list))
    hub_scales = np.linspace(0.85, 1.25, len(hub_list))
    rows: list[pd.DataFrame] = []

    for s_idx, sku in enumerate(sku_list):
        for h_idx, hub in enumerate(hub_list):
            mu_true = float(round(base_means[s_idx] * hub_scales[h_idx] * rng.uniform(0.92, 1.08), 2))
            r_true = float(round(rng.uniform(2.5, 5.5), 2))
            p_true = r_true / (r_true + mu_true)

            demand = rng.negative_binomial(r_true, p_true, size=int(days))
            inventory = rng.poisson(max(float(cover) * mu_true, 0.25), size=int(days))
            sales = np.minimum(demand, inventory)
            stockout = demand >= inventory

            rows.append(
                pd.DataFrame(
                    {
                        "day": np.arange(int(days), dtype=int),
                        "sku": sku,
                        "hub": hub,
                        "inventory": inventory.astype(int),
                        "sales": sales.astype(int),
                        "stockout": stockout.astype(bool),
                        "true_demand": demand.astype(int),
                        "lost_units": np.maximum(demand - inventory, 0).astype(int),
                        "mu_true": mu_true,
                        "r_true": r_true,
                    }
                )
            )

    return pd.concat(rows, ignore_index=True)


def load_catalog(path: str | Path) -> pd.DataFrame:
    """Load and validate an external dark-store sales CSV ledger."""
    df = pd.read_csv(path)
    required = {"sku", "hub", "sales", "inventory"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in catalog CSV: {sorted(missing)}")
    if df.empty:
        raise ValueError("Catalog CSV is empty.")

    out = df.copy()
    out["sku"] = out["sku"].astype(str)
    out["hub"] = out["hub"].astype(str)
    out["sales"] = pd.to_numeric(out["sales"], errors="raise").astype(int)
    out["inventory"] = pd.to_numeric(out["inventory"], errors="raise").astype(int)

    if (out["sales"] < 0).any() or (out["inventory"] < 0).any():
        raise ValueError("Columns 'sales' and 'inventory' must be nonnegative.")

    if "day" not in out.columns:
        out["day"] = out.groupby(["sku", "hub"]).cumcount()

    if "stockout" in out.columns:
        out["stockout"] = out["stockout"].astype(bool)
    elif "closing_stock" in out.columns:
        closing = pd.to_numeric(out["closing_stock"], errors="raise")
        out["stockout"] = (closing <= 0) | (out["sales"] >= out["inventory"])
    else:
        out["stockout"] = out["sales"] >= out["inventory"]

    return out
