"""Streamlit demo covering both synthetic NB panels and real FreshRetailNet-50K series."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.bridge import ReplenishmentBridge
from src.data import make_panel
from src.eval import fill_from_fits, recovery
from src.fit import fit_panel, fits_frame
from src.freshretail import load_freshretail_sample, run_freshretail_benchmark

st.set_page_config(page_title="Demand-Uncensor", layout="wide")
st.title("Demand-Uncensor")
st.caption("Right-censored likelihood for the retail sales an empty shelf hid.")


@st.cache_data(show_spinner="Fitting the censored NB means…")
def study(days: int, cover: float, seed: int, lead_time: int, service: float, case_pack: int):
    panel = make_panel(days=days, cover=cover, seed=seed)
    cut = int(days * 0.7)
    train_panel = panel.loc[panel["day"] < cut]
    fits = fit_panel(train_panel)
    table = fits_frame(fits)
    metrics = recovery(fits)
    fills = fill_from_fits(panel, fits, lead_time=lead_time, service=service, cut=cut)

    bridge = ReplenishmentBridge(case_pack=case_pack)
    latent_df = bridge.impute_latent_history(train_panel, fits)
    latent_summary = (
        latent_df.groupby(["sku", "hub"], as_index=False)[["sales", "latent_demand"]]
        .mean()
        .rename(columns={"sales": "avg_sales", "latent_demand": "mean_latent_demand"})
    )
    rec = bridge.recommend(fits, lead_time=lead_time, service=service, case_pack=case_pack)

    series_view = (
        table.merge(rec[["sku", "hub", "order_up_to"]], on=["sku", "hub"])
        .merge(latent_summary[["sku", "hub", "mean_latent_demand"]], on=["sku", "hub"])
    )
    return series_view, metrics, fills.groupby("estimator")[["unit_fill", "cycle_service"]].mean()


@st.cache_data(show_spinner="Fitting continuous Hurdle Gamma on FreshRetailNet-50K…")
def real_study(cover: float, seed: int, service: float):
    sample_df = load_freshretail_sample()
    metrics, series_df, fills = run_freshretail_benchmark(
        sample_df,
        cover=cover,
        seed=seed,
        lead_time=2,
        service=service,
    )
    return series_df, metrics, fills.groupby("estimator")[["unit_fill", "cycle_service"]].mean()


with st.sidebar:
    st.header("Shelf Controls")
    cover = st.slider("Inventory cover (fraction of mean)", 0.5, 2.0, 0.85, step=0.05)
    days = st.slider("Days (synthetic panel)", 60, 140, 120, step=10)
    seed = st.number_input("Seed", min_value=0, max_value=999, value=7)
    service = st.slider("Service target", 0.80, 0.99, 0.95, step=0.01)
    case_pack = st.number_input("Case pack (units)", min_value=1, max_value=48, value=6)

tab_syn, tab_real = st.tabs([
    "Synthetic Panel (Negative Binomial)",
    "Real Data: FreshRetailNet-50K (Hurdle Gamma)",
])

with tab_syn:
    table, metrics, fills = study(int(days), float(cover), int(seed), 2, float(service), int(case_pack))
    left, mid, right = st.columns(3)
    left.metric("Censored relative MAE", f"{metrics['censored_mae']:.1%}")
    mid.metric("Sales-mean relative MAE", f"{metrics['sales_mae']:.1%}")
    right.metric("Stockout rate", f"{metrics['stockout_rate']:.0%}")

    st.subheader("Mean demand and imputed latent history by series")
    chart = table.set_index(table["sku"] + " · " + table["hub"])[
        ["mu_true", "censored_mean", "mean_latent_demand", "sales_mean", "drop_mean"]
    ]
    st.bar_chart(chart)

    st.subheader("Holdout replenishment (shared NB dispersion vs. naive Poisson)")
    st.dataframe(fills.round(3), width="stretch")
    st.caption(
        "Censored NB, Sales mean, and Drop stockouts share the same fitted NB dispersion r_hat; "
        "Sales mean (Poisson) isolates the naive-variance baseline. "
        f"The 90% Wald interval contains the true mean in {metrics['interval_hits']}/{metrics['series_count']} "
        f"({metrics['interval_coverage']:.0%}) of series. "
        f"Lost units on fit window: {metrics['lost_units_est']:,.0f} estimated vs {metrics['lost_units_true']:,.0f} missed. "
        f"Average bias: censored {metrics['censored_bias']:+.1%}, sales {metrics['sales_bias']:+.1%}, "
        f"drop {metrics['drop_bias']:+.1%}."
    )

    st.subheader("Series estimates & ReplenishmentBridge order-up-to quantities")
    st.dataframe(table.round(2).sort_values(["sku", "hub"]), width="stretch", hide_index=True)

with tab_real:
    real_cover = st.radio(
        "Masking scenario on 300 real in-stock FreshRetailNet-50K series (CC BY 4.0)",
        options=[0.90, 1.75],
        format_func=lambda c: "Tight cover (0.90 · ~55% stockouts)" if c < 1.2 else "Moderate cover (1.75 · ~20% stockouts)",
        horizontal=True,
    )
    r_series, r_metrics, r_fills = real_study(float(real_cover), int(seed), float(service))
    rc1, rc2, rc3 = st.columns(3)
    rc1.metric("Censored Gamma MAE", f"{r_metrics['censored_mae']:.1%}")
    rc2.metric("Sales-mean MAE", f"{r_metrics['sales_mae']:.1%}")
    rc3.metric("Masked stockout rate", f"{r_metrics['stockout_rate']:.1%}")

    st.subheader("Real-data normalized sales recovery (first 25 series)")
    r_chart = r_series.head(25).copy()
    r_chart["series"] = r_chart["store_id"].astype(str) + " · " + r_chart["product_id"].astype(str)
    st.bar_chart(r_chart.set_index("series")[["mu_true", "censored_mean", "sales_mean", "drop_mean"]])

    st.subheader("Holdout replenishment on untouched real in-stock days (shared Gamma shape k_hat)")
    st.dataframe(r_fills.round(3), width="stretch")
    st.caption(
        f"300 store-product series from Dingdong-Inc/FreshRetailNet-50K (CC BY 4.0). "
        f"Masked lost normalized demand: {r_metrics['lost_units_est']:,.1f} estimated vs "
        f"{r_metrics['lost_units_true']:,.1f} actual. "
        f"Bias: Censored Gamma {r_metrics['censored_bias']:+.1%}, "
        f"Sales {r_metrics['sales_bias']:+.1%}, Drop {r_metrics['drop_bias']:+.1%}."
    )
