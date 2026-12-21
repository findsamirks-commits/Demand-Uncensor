"""Censored Negative Binomial likelihood, conditional excess demand, and service quantiles."""

from __future__ import annotations

import numpy as np
from scipy.special import betainc, gammaln
from scipy.stats import nbinom

EPS = 1e-12


def _to_prob(mu: float, r: float) -> tuple[float, float]:
    """Convert (mean mu, dispersion r) to Negative Binomial (r, p) with variance mu + mu^2 / r."""
    mu_safe = float(max(mu, EPS))
    r_safe = float(max(r, EPS))
    p = r_safe / (r_safe + mu_safe)
    p = float(np.clip(p, EPS, 1.0 - EPS))
    return r_safe, p


def nb_log_pmf(k: np.ndarray, mu: float, r: float) -> np.ndarray:
    """Exact log P(D = k | mu, r) for nonnegative integer demand k."""
    k_arr = np.asarray(k, dtype=np.float64)
    r_safe, p = _to_prob(mu, r)
    return (
        gammaln(k_arr + r_safe)
        - gammaln(r_safe)
        - gammaln(k_arr + 1.0)
        + r_safe * np.log(p)
        + k_arr * np.log1p(-p)
    )


def nb_survival(k: np.ndarray, mu: float, r: float) -> np.ndarray:
    """Exact tail probability P(D >= k | mu, r) for nonnegative integer threshold k."""
    k_arr = np.asarray(k, dtype=np.float64)
    r_safe, p = _to_prob(mu, r)
    out = np.ones_like(k_arr, dtype=np.float64)
    pos = k_arr >= 1.0
    if np.any(pos):
        # For D ~ NB(r, p), P(D >= k) = I_{1-p}(k, r)
        out[pos] = np.clip(betainc(k_arr[pos], r_safe, 1.0 - p), EPS, 1.0)
    return out


def censored_log_likelihood(
    sales: np.ndarray,
    inventory: np.ndarray,
    stockout: np.ndarray,
    mu: float,
    r: float,
) -> float:
    """Evaluate censored NB log-likelihood: P(D = sales) in stock, P(D >= inventory) on sellout."""
    sales_arr = np.asarray(sales, dtype=np.float64)
    inv_arr = np.asarray(inventory, dtype=np.float64)
    out_mask = np.asarray(stockout, dtype=bool)

    total = 0.0
    uncensored = ~out_mask
    if np.any(uncensored):
        total += float(np.sum(nb_log_pmf(sales_arr[uncensored], mu, r)))

    # Days with zero opening inventory and stockout carry no threshold information: P(D >= 0) = 1.
    informative_censored = out_mask & (inv_arr >= 1.0)
    if np.any(informative_censored):
        surv = nb_survival(inv_arr[informative_censored], mu, r)
        total += float(np.sum(np.log(surv)))

    return total


def conditional_expected_demand(inventory: np.ndarray, mu: float, r: float) -> np.ndarray:
    """Compute E[D | D >= inventory, mu, r] analytically using the NB shift identity."""
    inv_arr = np.asarray(inventory, dtype=np.float64)
    r_safe, p = _to_prob(mu, r)
    out = np.full_like(inv_arr, float(mu), dtype=np.float64)

    eq_one = inv_arr == 1.0
    if np.any(eq_one):
        prob_ge_1 = max(1.0 - (p ** r_safe), EPS)
        out[eq_one] = max(float(mu) / prob_ge_1, 1.0)

    ge_two = inv_arr >= 2.0
    if np.any(ge_two):
        k = inv_arr[ge_two]
        denom = np.clip(betainc(k, r_safe, 1.0 - p), EPS, 1.0)
        num = np.clip(betainc(k - 1.0, r_safe + 1.0, 1.0 - p), 0.0, 1.0)
        cond = float(mu) * (num / denom)
        out[ge_two] = np.maximum(cond, k)

    return out


def excess_demand(inventory: np.ndarray, mu: float, r: float) -> np.ndarray:
    """Expected unrecorded demand above inventory on sellout days: E[D - I | D >= I]."""
    inv_arr = np.asarray(inventory, dtype=np.float64)
    expected_total = conditional_expected_demand(inv_arr, mu, r)
    return np.maximum(expected_total - inv_arr, 0.0)


def service_quantile(mu: float, r: float, lead_time: int = 2, service: float = 0.95) -> int:
    """Order-up-to quantile covering `lead_time` i.i.d. NB(mu, r) days at target `service`."""
    days = int(max(lead_time, 1))
    target = float(np.clip(service, EPS, 1.0 - 1e-6))
    r_total = float(max(r, EPS)) * days
    p = r_total / (r_total + float(max(mu, EPS)) * days)
    p = float(np.clip(p, EPS, 1.0 - EPS))
    return int(nbinom.ppf(target, r_total, p))
