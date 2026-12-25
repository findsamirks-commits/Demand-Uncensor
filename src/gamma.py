"""Right-censored Hurdle Gamma model for normalized continuous retail demand."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import gammaincc, gammaln
from scipy.stats import gamma as scipy_gamma

from src.optimize import nelder_mead

EPS = 1e-12


@dataclass(frozen=True)
class GammaSeriesFit:
    """Estimated censored Hurdle Gamma parameters and baselines for one normalized series."""

    store_id: int
    product_id: int
    censored_mean: float
    mu_pos: float
    k_hat: float
    pi_pos: float
    sales_mean: float
    drop_mean: float
    stockout_rate: float
    n_days: int
    n_stockouts: int
    lost_units_est: float
    lost_units_true: float
    mu_true: float


def gamma_log_pdf(x: np.ndarray, mu_pos: float, k: float) -> np.ndarray:
    """Exact Gamma(k, scale=mu_pos/k) log-density on positive continuous sales x."""
    x_arr = np.maximum(np.asarray(x, dtype=np.float64), EPS)
    k_safe = float(max(k, EPS))
    scale = float(max(mu_pos, EPS)) / k_safe
    return (k_safe - 1.0) * np.log(x_arr) - x_arr / scale - k_safe * np.log(scale) - gammaln(k_safe)


def gamma_survival(cap: np.ndarray, mu_pos: float, k: float) -> np.ndarray:
    """Exact upper tail P(D+ >= cap | mu_pos, k) = gammaincc(k, cap / scale)."""
    c_arr = np.asarray(cap, dtype=np.float64)
    k_safe = float(max(k, EPS))
    scale = float(max(mu_pos, EPS)) / k_safe
    out = np.ones_like(c_arr, dtype=np.float64)
    pos = c_arr > 0.0
    if np.any(pos):
        out[pos] = np.clip(gammaincc(k_safe, c_arr[pos] / scale), EPS, 1.0)
    return out


def censored_gamma_log_likelihood(
    sales: np.ndarray,
    cap: np.ndarray,
    stockout: np.ndarray,
    mu_pos: float,
    k: float,
) -> float:
    """Right-censored Gamma log-likelihood over positive in-stock sales and positive stockout caps."""
    s = np.asarray(sales, dtype=np.float64)
    c = np.asarray(cap, dtype=np.float64)
    out = np.asarray(stockout, dtype=bool)

    pos_in = (~out) & (s > 0.0)
    pos_out = out & (c > 0.0)

    total = 0.0
    if np.any(pos_in):
        total += float(np.sum(gamma_log_pdf(s[pos_in], mu_pos, k)))
    if np.any(pos_out):
        total += float(np.sum(np.log(gamma_survival(c[pos_out], mu_pos, k))))
    return total


def gamma_excess_demand(cap: np.ndarray, mu_pos: float, k: float) -> np.ndarray:
    """Exact E[D+ - cap | D+ >= cap] via the Gamma incomplete-ratio identity."""
    c_arr = np.asarray(cap, dtype=np.float64)
    k_safe = float(max(k, EPS))
    mu_safe = float(max(mu_pos, EPS))
    scale = mu_safe / k_safe

    out = np.full_like(c_arr, mu_safe, dtype=np.float64)
    pos = c_arr > 0.0
    if np.any(pos):
        c_pos = c_arr[pos]
        denom = np.clip(gammaincc(k_safe, c_pos / scale), EPS, 1.0)
        num = np.clip(gammaincc(k_safe + 1.0, c_pos / scale), 0.0, 1.0)
        cond_total = np.maximum(mu_safe * (num / denom), c_pos)
        out[pos] = np.maximum(cond_total - c_pos, 0.0)
    return out


def gamma_service_quantile(
    mu_total: float,
    k: float,
    pi_pos: float = 1.0,
    lead_time: int = 2,
    service: float = 0.95,
) -> float:
    """Order-up-to quantile for `lead_time` i.i.d. Gamma days sharing shape `k`."""
    days = int(max(lead_time, 1))
    mu_pos = max(float(mu_total) / max(float(pi_pos), 0.05), EPS)
    k_safe = float(max(k, 0.1))
    scale = mu_pos / k_safe
    target = float(np.clip(service, EPS, 1.0 - 1e-6))
    return float(scipy_gamma.ppf(target, a=k_safe * days, scale=scale))


def fit_gamma_series(
    sales: np.ndarray,
    cap: np.ndarray,
    stockout: np.ndarray,
    store_id: int = 0,
    product_id: int = 0,
    mu_true: float = float("nan"),
    lost_units_true: float = float("nan"),
    max_iter: int = 350,
) -> GammaSeriesFit:
    """Fit right-censored Hurdle Gamma parameters via NumPy Nelder-Mead."""
    s = np.asarray(sales, dtype=np.float64)
    c = np.asarray(cap, dtype=np.float64)
    out = np.asarray(stockout, dtype=bool)

    zero_in = (~out) & (s <= 0.0)
    pos_in = (~out) & (s > 0.0)
    pos_out = out & (c > 0.0)

    n_zero = int(np.sum(zero_in))
    n_pos_obs = int(np.sum(pos_in) + np.sum(pos_out))
    pi_pos = float(np.clip(n_pos_obs / max(n_zero + n_pos_obs, 1), 0.05, 1.0))

    s_mean = float(np.mean(s)) if s.size else 0.0
    d_mean = float(np.mean(s[~out])) if np.any(~out) else s_mean
    out_rate = float(np.mean(out)) if out.size else 0.0

    s_pos_mean = float(np.mean(s[pos_in | pos_out])) if n_pos_obs > 0 else 0.5
    mu0 = float(np.clip(max(s_pos_mean, 0.05) / max(1.0 - 0.5 * out_rate, 0.25), 1e-3, 500.0))

    def nll(theta_vec: np.ndarray) -> float:
        mu_p = float(np.exp(np.clip(theta_vec[0], np.log(1e-3), np.log(500.0))))
        k = float(np.exp(np.clip(theta_vec[1], np.log(0.1), np.log(200.0))))
        ll = censored_gamma_log_likelihood(s, c, out, mu_p, k)
        if np.any(pos_in):
            return -ll
        penalty = 1e-3 * (theta_vec[0] - np.log(mu0)) ** 2 + 1e-3 * (theta_vec[1] - np.log(2.0)) ** 2
        return -ll + penalty

    opt = nelder_mead(
        nll,
        x0=np.array([np.log(mu0), np.log(2.0)], dtype=np.float64),
        step=np.array([0.25, 0.35], dtype=np.float64),
        max_iter=max_iter,
    )
    mu_p = float(np.exp(np.clip(opt.x[0], np.log(1e-3), np.log(500.0))))
    k_hat = float(np.exp(np.clip(opt.x[1], np.log(0.1), np.log(200.0))))
    mu_total = pi_pos * mu_p

    lost_est = float(np.sum(gamma_excess_demand(c[pos_out], mu_p, k_hat))) if np.any(pos_out) else 0.0

    return GammaSeriesFit(
        store_id=int(store_id),
        product_id=int(product_id),
        censored_mean=mu_total,
        mu_pos=mu_p,
        k_hat=k_hat,
        pi_pos=pi_pos,
        sales_mean=s_mean,
        drop_mean=d_mean,
        stockout_rate=out_rate,
        n_days=int(s.size),
        n_stockouts=int(np.sum(out)),
        lost_units_est=lost_est,
        lost_units_true=float(lost_units_true),
        mu_true=float(mu_true),
    )
