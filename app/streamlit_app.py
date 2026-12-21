"""Streamlit demo. A tighter cover hides more demand; the likelihood puts it back."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import make_panel
from src.eval import fill_from_fits, recovery
from src.fit import fit_panel, fits_frame

st.set_page_config(page_title="Demand-Uncensor", layout="wide")
st.title("Demand-Uncensor")
st.caption("A censored negative binomial for the sales an empty shelf hid.")


@st.cache_data(show_spinner="Fitting the censored means…")
def study(days: int, cover: float, seed: int, lead_time: int, service: float):
    panel = make_panel(days=days, cover=cover, seed=seed)
    cut = int(days * 0.7)
    fits = fit_panel(panel.loc[panel["day"] < cut])
    table = fits_frame(fits)
    metrics = recovery(fits)
    fills = fill_from_fits(panel, fits, lead_time=lead_time, service=service, cut=cut)
    return table, metrics, fills.groupby("estimator")[["unit_fill", "cycle_service"]].mean()


with st.sidebar:
    st.header("Shelf")
    cover = st.slider("Inventory cover (fraction of the true mean)", 0.5, 2.0, 0.85, step=0.05)
    days = st.slider("Days", 60, 140, 90, step=10)
    seed = st.number_input("Seed", min_value=0, max_value=999, value=7)
    service = st.slider("Service target", 0.80, 0.99, 0.95, step=0.01)

table, metrics, fills = study(int(days), float(cover), int(seed), 2, float(service))
left, mid, right = st.columns(3)
left.metric("Censored relative MAE", f"{metrics['censored_mae']:.1%}")
mid.metric("Sales-mean relative MAE", f"{metrics['sales_mae']:.1%}")
right.metric("Stockout rate", f"{metrics['stockout_rate']:.0%}")

st.subheader("Mean demand by series")
chart = table.set_index(table["sku"] + " · " + table["hub"])[["mu_true", "censored_mean", "sales_mean", "drop_mean"]]
st.bar_chart(chart)

st.subheader("Holdout replenishment")
st.dataframe(fills.round(3), width="stretch")
st.caption(
    "Unit fill is demand served by a two-day order-up-to level. "
    "Cycle service is the share of those two-day windows the level covered. "
    f"The 90% interval contains the true mean in {metrics['interval_coverage']:.0%} of series. "
    f"Average bias: censored {metrics['censored_bias']:+.1%}, sales {metrics['sales_bias']:+.1%}, "
    f"drop {metrics['drop_bias']:+.1%}."
)

st.subheader("Series estimates")
st.dataframe(
    table.round(2).sort_values(["sku", "hub"]),
    width="stretch",
    hide_index=True,
)
