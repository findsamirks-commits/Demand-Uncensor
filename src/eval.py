"""Recovery accuracy and holdout replenishment fill/cycle-service evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import poisson

from src.fit import SeriesFit
from src.nb import service_quantile


def recovery(fits: list[SeriesFit]) -> dict[str, float]:
    """Compute relative MAE, relative bias, stockout rate, and Wald CI coverage across fits."""
    mu_true = np.array([f.mu_true for f in fits], dtype=np.float64)
    censored = np.array([f.censored_mean for f in fits], dtype=np.float64)
    sales = np.array([f.sales_mean for f in fits], dtype=np.float64)
    drop = np.array([f.drop_mean for f in fits], dtype=np.float64)
    ci_low = np.array([f.ci_low for f in fits], dtype=np.float64)
    ci_high = np.array([f.ci_high for f in fits], dtype=np.float64)

    total_days = sum(f.n_days for f in fits)
    total_stockouts = sum(f.n_stockouts for f in fits)
    stockout_rate = float(total_days and (total_stockouts / total_days))

    rel_c = (censored - mu_true) / mu_true
    rel_s = (sales - mu_true) / mu_true
    rel_d = (drop - mu_true) / mu_true
    covered = (mu_true >= ci_low) & (mu_true <= ci_high)

    return {
        "censored_mae": float(np.mean(np.abs(rel_c))),
        "censored_bias": float(np.mean(rel_c)),
        "sales_mae": float(np.mean(np.abs(rel_s))),
        "sales_bias": float(np.mean(rel_s)),
        "drop_mae": float(np.mean(np.abs(rel_d))),
        "drop_bias": float(np.mean(rel_d)),
        "stockout_rate": stockout_rate,
        "interval_coverage": float(np.mean(covered)),
        "interval_hits": int(np.sum(covered)),
        "series_count": int(len(fits)),
        "lost_units_est": float(sum(f.lost_units_est for f in fits)),
        "lost_units_true": float(sum(f.lost_units_true for f in fits)),
    }


def _poisson_order_up_to(mean_daily: float, lead_time: int, service: float) -> int:
    """Naive Poisson base-stock quantile ignoring overdispersion."""
    lam = max(float(mean_daily) * int(lead_time), 1e-6)
    return int(poisson.ppf(float(service), lam))


def fill_from_fits(
    panel: pd.DataFrame,
    fits: list[SeriesFit],
    lead_time: int = 2,
    service: float = 0.95,
    cut: int | None = None,
    include_poisson: bool = True,
) -> pd.DataFrame:
    """Evaluate holdout unit fill and cycle service using one shared NB dispersion per series.

    Scoring all three mean estimators (Censored NB, Sales mean, Drop stockouts) through the
    same `service_quantile(..., r=fit.r_hat)` isolates the effect of mean uncensoring from
    the dispersion model. Optionally appends `Sales mean (Poisson)` as a naive-variance reference.
    """
    if cut is None:
        cut = int(panel["day"].nunique() * 0.7)

    holdout = panel.loc[panel["day"] >= int(cut)].copy()
    demand_col = "true_demand" if "true_demand" in holdout.columns else "sales"
    step = int(max(lead_time, 1))
    fit_map = {(f.sku, f.hub): f for f in fits}

    records: list[dict[str, object]] = []
    for (sku, hub), grp in holdout.groupby(["sku", "hub"], sort=True):
        fit = fit_map[(str(sku), str(hub))]
        dem = grp.sort_values("day")[demand_col].to_numpy(dtype=np.float64)
        n_win = dem.size // step
        if n_win == 0:
            continue
        windows = dem[: n_win * step].reshape(n_win, step).sum(axis=1)
        total_dem = float(np.sum(windows))

        levels = {
            "Censored NB": service_quantile(fit.censored_mean, fit.r_hat, lead_time=step, service=service),
            "Sales mean": service_quantile(fit.sales_mean, fit.r_hat, lead_time=step, service=service),
            "Drop stockouts": service_quantile(fit.drop_mean, fit.r_hat, lead_time=step, service=service),
        }
        if include_poisson:
            levels["Sales mean (Poisson)"] = _poisson_order_up_to(
                fit.sales_mean, lead_time=step, service=service
            )

        for name, level in levels.items():
            served = np.minimum(windows, level)
            u_fill = float(np.sum(served) / total_dem) if total_dem > 0 else 1.0
            c_serv = float(np.mean(windows <= level))
            records.append(
                {
                    "sku": str(sku),
                    "hub": str(hub),
                    "estimator": name,
                    "order_up_to": int(level),
                    "unit_fill": u_fill,
                    "cycle_service": c_serv,
                }
            )

    return pd.DataFrame(records)
