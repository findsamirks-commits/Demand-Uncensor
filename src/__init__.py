"""Demand-Uncensor: Censored NB and Gamma demand recovery for stockout-truncated retail sales."""

from src.baselines import drop_stockouts_mean, sales_mean, summarize_baselines
from src.bridge import ReplenishmentBridge
from src.data import load_catalog, make_panel
from src.eval import fill_from_fits, recovery
from src.fit import fit_panel, fit_series, fits_frame
from src.gamma import fit_gamma_series, gamma_excess_demand, gamma_service_quantile

__all__ = [
    "ReplenishmentBridge",
    "drop_stockouts_mean",
    "fill_from_fits",
    "fit_gamma_series",
    "fit_panel",
    "fit_series",
    "fits_frame",
    "gamma_excess_demand",
    "gamma_service_quantile",
    "load_catalog",
    "make_panel",
    "recovery",
    "sales_mean",
    "summarize_baselines",
]
