"""Per-series censored Negative Binomial fitting and nominal Wald confidence intervals."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm

from src.baselines import drop_stockouts_mean, sales_mean
from src.nb import censored_log_likelihood, excess_demand
from src.optimize import nelder_mead


@dataclass(frozen=True)
class SeriesFit:
    """Estimated demand parameters, baselines, and uncertainty interval for one SKU-hub."""

    sku: str
    hub: str
    censored_mean: float
    r_hat: float
    ci_low: float
    ci_high: float
    sales_mean: float
    drop_mean: float
    stockout_rate: float
    n_days: int
    n_stockouts: int
    lost_units_est: float
    lost_units_true: float
    mu_true: float
    r_true: float
    converged: bool


def _numerical_hessian(fn, x: np.ndarray, h: float = 1e-3) -> np.ndarray:
    """Central finite-difference 2x2 Hessian at the optimum."""
    dim = x.size
    hess = np.zeros((dim, dim), dtype=np.float64)
    f0 = float(fn(x))

    for i in range(dim):
        ei = np.zeros(dim, dtype=np.float64)
        ei[i] = h
        fp = float(fn(x + ei))
        fm = float(fn(x - ei))
        hess[i, i] = (fp - 2.0 * f0 + fm) / (h * h)

        for j in range(i + 1, dim):
            ej = np.zeros(dim, dtype=np.float64)
            ej[j] = h
            fpp = float(fn(x + ei + ej))
            fpm = float(fn(x + ei - ej))
            fmp = float(fn(x - ei + ej))
            fmm = float(fn(x - ei - ej))
            val = (fpp - fpm - fmp + fmm) / (4.0 * h * h)
            hess[i, j] = val
            hess[j, i] = val

    return hess


def _wald_interval_log_mu(
    nll_fn,
    theta_hat: np.ndarray,
    mu_hat: float,
    confidence: float,
) -> tuple[float, float]:
    """Invert numerical Hessian of negative log-likelihood for nominal Wald interval on mu."""
    z = float(norm.ppf(0.5 + 0.5 * confidence))
    hess = _numerical_hessian(nll_fn, theta_hat)

    var_log_mu = np.nan
    try:
        eigvals = np.linalg.eigvalsh(hess)
        if np.all(eigvals > 1e-8):
            cov = np.linalg.inv(hess)
            var_log_mu = float(cov[0, 0])
    except np.linalg.LinAlgError:
        var_log_mu = np.nan

    if not np.isfinite(var_log_mu) or var_log_mu <= 0.0:
        curv = max(float(hess[0, 0]), 1e-2)
        var_log_mu = 1.0 / curv

    se_log_mu = float(np.sqrt(var_log_mu))
    low = float(mu_hat * np.exp(-z * se_log_mu))
    high = float(mu_hat * np.exp(z * se_log_mu))
    return low, high


def fit_series(
    series_df: pd.DataFrame,
    confidence: float = 0.90,
    min_mu: float = 0.05,
    max_mu: float = 10000.0,
    min_r: float = 0.05,
    max_r: float = 500.0,
    max_iter: int = 400,
) -> SeriesFit:
    """Fit censored NB(mu, r) parameters to one (sku, hub) time series."""
    sku = str(series_df["sku"].iloc[0])
    hub = str(series_df["hub"].iloc[0])
    sales = series_df["sales"].to_numpy(dtype=np.float64)
    inventory = series_df["inventory"].to_numpy(dtype=np.float64)
    stockout = series_df["stockout"].to_numpy(dtype=bool)

    s_mean = sales_mean(sales)
    d_mean = drop_stockouts_mean(sales, stockout)
    out_rate = float(np.mean(stockout)) if stockout.size else 0.0

    # Initialize above raw sales mean using non-parametric stockout boost
    mu_init = float(np.clip(max(s_mean, 0.5) / max(1.0 - 0.5 * out_rate, 0.25), min_mu, max_mu))
    r_init = 3.5

    def nll(theta: np.ndarray) -> float:
        log_mu, log_r = float(theta[0]), float(theta[1])
        mu = float(np.exp(np.clip(log_mu, np.log(min_mu), np.log(max_mu))))
        r = float(np.exp(np.clip(log_r, np.log(min_r), np.log(max_r))))
        ll = censored_log_likelihood(sales, inventory, stockout, mu, r)
        # Weak boundary safeguard if a series has zero uncensored observations
        if not np.all(stockout):
            return -ll
        penalty = 1e-4 * (log_mu - np.log(mu_init)) ** 2 + 1e-4 * (log_r - np.log(r_init)) ** 2
        return -ll + penalty

    opt = nelder_mead(
        nll,
        x0=np.array([np.log(mu_init), np.log(r_init)], dtype=np.float64),
        step=np.array([0.25, 0.35], dtype=np.float64),
        max_iter=max_iter,
    )
    mu_hat = float(np.exp(np.clip(opt.x[0], np.log(min_mu), np.log(max_mu))))
    r_hat = float(np.exp(np.clip(opt.x[1], np.log(min_r), np.log(max_r))))
    theta_hat = np.array([np.log(mu_hat), np.log(r_hat)], dtype=np.float64)
    ci_low, ci_high = _wald_interval_log_mu(nll, theta_hat, mu_hat, confidence)

    if np.any(stockout):
        lost_est = float(np.sum(excess_demand(inventory[stockout], mu_hat, r_hat)))
    else:
        lost_est = 0.0

    lost_true = (
        float(series_df["lost_units"].sum()) if "lost_units" in series_df.columns else float("nan")
    )
    mu_true = float(series_df["mu_true"].iloc[0]) if "mu_true" in series_df.columns else float("nan")
    r_true = float(series_df["r_true"].iloc[0]) if "r_true" in series_df.columns else float("nan")

    return SeriesFit(
        sku=sku,
        hub=hub,
        censored_mean=mu_hat,
        r_hat=r_hat,
        ci_low=ci_low,
        ci_high=ci_high,
        sales_mean=s_mean,
        drop_mean=d_mean,
        stockout_rate=out_rate,
        n_days=int(len(series_df)),
        n_stockouts=int(np.sum(stockout)),
        lost_units_est=lost_est,
        lost_units_true=lost_true,
        mu_true=mu_true,
        r_true=r_true,
        converged=bool(opt.converged),
    )


def fit_panel(
    panel: pd.DataFrame,
    confidence: float = 0.90,
    max_iter: int = 400,
) -> list[SeriesFit]:
    """Fit censored Negative Binomial parameters independently per (sku, hub) series."""
    fits: list[SeriesFit] = []
    for (_, _), grp in panel.groupby(["sku", "hub"], sort=True):
        fits.append(fit_series(grp, confidence=confidence, max_iter=max_iter))
    return fits


def fits_frame(fits: list[SeriesFit]) -> pd.DataFrame:
    """Convert fitted series objects to a tabular summary DataFrame."""
    if not fits:
        return pd.DataFrame()
    return pd.DataFrame([asdict(f) for f in fits])
