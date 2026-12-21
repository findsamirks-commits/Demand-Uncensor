"""Naive shelf baselines that ignore right-censoring on stockout days."""

from __future__ import annotations

import numpy as np
import pandas as pd


def sales_mean(sales: np.ndarray) -> float:
    """Sample average of recorded units sold across all days."""
    arr = np.asarray(sales, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    return float(np.mean(arr))


def drop_stockouts_mean(sales: np.ndarray, stockout: np.ndarray) -> float:
    """Sample average restricted to days that closed with remaining stock."""
    arr = np.asarray(sales, dtype=np.float64)
    out_mask = np.asarray(stockout, dtype=bool)
    in_stock = arr[~out_mask]
    if in_stock.size == 0:
        return sales_mean(arr)
    return float(np.mean(in_stock))


def summarize_baselines(panel: pd.DataFrame) -> pd.DataFrame:
    """Compute both naive baselines per (sku, hub) series."""
    records: list[dict[str, float | str]] = []
    for (sku, hub), grp in panel.groupby(["sku", "hub"], sort=True):
        sales = grp["sales"].to_numpy()
        out = grp["stockout"].to_numpy(dtype=bool)
        records.append(
            {
                "sku": str(sku),
                "hub": str(hub),
                "sales_mean": sales_mean(sales),
                "drop_mean": drop_stockouts_mean(sales, out),
                "stockout_rate": float(np.mean(out)),
            }
        )
    return pd.DataFrame(records)
