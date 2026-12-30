"""Unit and integration tests for Demand-Uncensor."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import gamma as scipy_gamma
from scipy.stats import nbinom

from src.baselines import drop_stockouts_mean, sales_mean
from src.bridge import ReplenishmentBridge
from src.data import make_panel
from src.eval import fill_from_fits, recovery
from src.fit import fit_panel
from src.freshretail import load_freshretail_sample, run_freshretail_benchmark
from src.gamma import gamma_excess_demand, gamma_log_pdf, gamma_survival
from src.nb import (
    censored_log_likelihood,
    conditional_expected_demand,
    excess_demand,
    nb_log_pmf,
    nb_survival,
    service_quantile,
)
from src.optimize import nelder_mead
from src.uncensor import main as cli_main


def test_nb_pmf_and_survival_match_scipy() -> None:
    mu, r = 18.5, 3.2
    p = r / (r + mu)
    ks = np.array([0, 1, 5, 18, 30])

    np.testing.assert_allclose(np.exp(nb_log_pmf(ks, mu, r)), nbinom.pmf(ks, r, p), atol=1e-10)
    expected_sf = np.array([1.0 if k == 0 else nbinom.sf(k - 1, r, p) for k in ks])
    np.testing.assert_allclose(nb_survival(ks, mu, r), expected_sf, atol=1e-10)


def test_conditional_expectation_above_threshold() -> None:
    mu, r = 20.0, 4.0
    inv = np.array([0, 1, 10, 25, 45])
    cond = conditional_expected_demand(inv, mu, r)
    exc = excess_demand(inv, mu, r)

    assert np.all(cond >= inv)
    assert np.all(exc >= 0.0)
    p = r / (r + mu)
    k = np.arange(15, 250)
    pmf = nbinom.pmf(k, r, p)
    direct = float(np.sum(k * pmf) / np.sum(pmf))
    np.testing.assert_allclose(conditional_expected_demand(np.array([15]), mu, r)[0], direct, rtol=1e-5)


def test_nelder_mead_quadratic_convergence() -> None:
    res = nelder_mead(lambda x: (x[0] - 2.5) ** 2 + 4.0 * (x[1] + 1.2) ** 2, x0=np.array([0.0, 0.0]))
    assert res.converged
    np.testing.assert_allclose(res.x, [2.5, -1.2], atol=1e-4)


def test_zero_inventory_days_are_uninformative() -> None:
    sales = np.array([4, 6, 0, 5])
    inv = np.array([10, 6, 0, 10])
    out = np.array([False, True, True, False])
    ll_with_zero = censored_log_likelihood(sales, inv, out, mu=8.0, r=3.0)
    ll_without_zero = censored_log_likelihood(
        sales[[0, 1, 3]], inv[[0, 1, 3]], out[[0, 1, 3]], mu=8.0, r=3.0
    )
    np.testing.assert_allclose(ll_with_zero, ll_without_zero, atol=1e-12)


def test_censored_recovery_and_shared_dispersion_holdout() -> None:
    for cover, expected_min_stockout in [(0.85, 0.50), (1.40, 0.15)]:
        panel = make_panel(days=120, cover=cover, seed=7)
        cut = int(120 * 0.7)
        fits = fit_panel(panel.loc[panel["day"] < cut])
        metrics = recovery(fits)
        fills = fill_from_fits(panel, fits, lead_time=2, service=0.95, cut=cut, include_poisson=True)
        by_est = fills.groupby("estimator")[["unit_fill", "cycle_service"]].mean()

        assert len(fits) == 15
        assert metrics["stockout_rate"] >= expected_min_stockout
        assert metrics["censored_mae"] < metrics["sales_mae"]
        assert metrics["sales_mae"] < metrics["drop_mae"]
        assert abs(metrics["censored_bias"]) < abs(metrics["sales_bias"])
        assert metrics["interval_coverage"] >= 0.70

        assert set(by_est.index) == {"Censored NB", "Sales mean", "Drop stockouts", "Sales mean (Poisson)"}
        assert by_est.loc["Censored NB", "cycle_service"] > by_est.loc["Sales mean", "cycle_service"]
        assert by_est.loc["Sales mean", "cycle_service"] > by_est.loc["Sales mean (Poisson)", "cycle_service"]


def test_replenishment_bridge_and_latent_imputation() -> None:
    panel = make_panel(days=90, cover=0.80, seed=11)
    fits = fit_panel(panel.loc[panel["day"] < 63])
    bridge = ReplenishmentBridge(tft_weight=0.5, case_pack=6)

    blended = bridge.blend_mean(censored_mean=20.0, tft_mean=24.0)
    assert blended == 22.0

    qty = bridge.order_up_to(20.0, 3.5, lead_time=2, service=0.95, tft_mean=24.0)
    raw = service_quantile(22.0, 3.5, lead_time=2, service=0.95)
    assert qty >= raw
    assert qty % 6 == 0

    history = bridge.impute_latent_history(panel, fits)
    out_rows = history.loc[history["stockout"]]
    in_rows = history.loc[~history["stockout"]]
    assert np.all(out_rows["latent_demand"] >= out_rows["inventory"])
    assert np.any(out_rows["excess_demand"] > 0.0)
    np.testing.assert_allclose(in_rows["latent_demand"], in_rows["sales"])


def test_cli_catalog_scoring(tmp_path) -> None:
    panel = make_panel(days=60, cover=0.85, seed=3)
    in_csv = tmp_path / "sales.csv"
    out_csv = tmp_path / "estimates.csv"
    panel[["day", "sku", "hub", "inventory", "sales", "stockout"]].to_csv(in_csv, index=False)

    cli_main(["--catalog", str(in_csv), "--out", str(out_csv), "--case-pack", "12"])
    res = pd.read_csv(out_csv)
    assert len(res) == 15
    assert {"censored_mean", "r_hat", "ci_low", "ci_high", "order_up_to"}.issubset(res.columns)
    assert (res["order_up_to"] % 12 == 0).all()


def test_gamma_identities_and_freshretail_real_benchmark() -> None:
    mu_pos, k = 1.8, 3.0
    scale = mu_pos / k
    xs = np.array([0.2, 0.8, 1.8, 3.5])
    np.testing.assert_allclose(np.exp(gamma_log_pdf(xs, mu_pos, k)), scipy_gamma.pdf(xs, a=k, scale=scale), atol=1e-10)
    np.testing.assert_allclose(gamma_survival(xs, mu_pos, k), scipy_gamma.sf(xs, a=k, scale=scale), atol=1e-10)

    exc = gamma_excess_demand(np.array([2.0]), mu_pos, k)[0]
    grid = np.linspace(2.0, 20.0, 20000)
    pdf = scipy_gamma.pdf(grid, a=k, scale=scale)
    direct_exc = float(np.trapezoid((grid - 2.0) * pdf, grid) / scipy_gamma.sf(2.0, a=k, scale=scale))
    assert exc == pytest.approx(direct_exc, rel=1e-3)

    sample = load_freshretail_sample()
    metrics, _, fills = run_freshretail_benchmark(sample.head(3000), cover=0.90, seed=7)
    by_est = fills.groupby("estimator")[["unit_fill", "cycle_service"]].mean()
    assert metrics["censored_mae"] < metrics["sales_mae"]
    assert metrics["sales_mae"] < metrics["drop_mae"]
    assert 0.0 < metrics["non_integer_share"] < 0.05
    assert metrics["non_integer_nonzero_share"] >= metrics["non_integer_share"]
    assert by_est.loc["Censored Gamma", "cycle_service"] > by_est.loc["Sales mean", "cycle_service"]
