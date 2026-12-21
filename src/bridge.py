"""ReplenishmentBridge: Connects censored demand recovery to retail-demand-tft and Deep-RL-Replenish."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from src.fit import SeriesFit
from src.nb import excess_demand, service_quantile


class ReplenishmentBridge:
    """Translates censored NB fits into case-packed order-up-to levels and latent demand histories.

    - Blends a `retail-demand-tft` forecast mean with the censored NB mean before computing
      the lead-time service quantile.
    - Rounds `order_up_to` upward to the nearest `case_pack` multiple.
    - Imputes `latent_demand` on sellout days (`inventory + excess_demand`) so downstream
      policies such as `Deep-RL-Replenish` train without stockout truncation bias.
    """

    def __init__(self, tft_weight: float = 0.50, case_pack: int = 1):
        self.tft_weight = float(np.clip(tft_weight, 0.0, 1.0))
        self.case_pack = int(max(case_pack, 1))

    def blend_mean(self, censored_mean: float, tft_mean: float | None = None) -> float:
        """Blend the censored NB mean with an upstream retail-demand-tft mean if supplied."""
        c_val = float(max(censored_mean, 0.0))
        if tft_mean is None or not np.isfinite(tft_mean):
            return c_val
        t_val = float(max(tft_mean, 0.0))
        return (1.0 - self.tft_weight) * c_val + self.tft_weight * t_val

    def order_up_to(
        self,
        censored_mean: float,
        r_hat: float,
        lead_time: int = 2,
        service: float = 0.95,
        tft_mean: float | None = None,
        case_pack: int | None = None,
    ) -> int:
        """Compute lead-time service quantile and round up to a valid case-pack multiple."""
        mu = self.blend_mean(censored_mean, tft_mean=tft_mean)
        raw_qty = service_quantile(mu, r_hat, lead_time=lead_time, service=service)
        pack = int(max(case_pack if case_pack is not None else self.case_pack, 1))
        return int(math.ceil(raw_qty / pack) * pack)

    def impute_latent_history(self, panel: pd.DataFrame, fits: list[SeriesFit]) -> pd.DataFrame:
        """Add `excess_demand` and `latent_demand` columns to daily history for RL replay."""
        fit_map = {(f.sku, f.hub): f for f in fits}
        out = panel.copy()
        excess_vals = np.zeros(len(out), dtype=np.float64)
        stockout_mask = out["stockout"].to_numpy(dtype=bool)
        inv_all = out["inventory"].to_numpy(dtype=np.float64)

        for (sku, hub), positions in out.groupby(["sku", "hub"], sort=False).groups.items():
            key = (str(sku), str(hub))
            if key not in fit_map:
                continue
            fit = fit_map[key]
            pos_arr = out.index.get_indexer(positions)
            sub_out = stockout_mask[pos_arr]
            if not np.any(sub_out):
                continue
            sellout_pos = pos_arr[sub_out]
            excess_vals[sellout_pos] = excess_demand(
                inv_all[sellout_pos], fit.censored_mean, fit.r_hat
            )

        out["excess_demand"] = np.round(excess_vals, 3)
        out["latent_demand"] = np.where(
            stockout_mask,
            inv_all + out["excess_demand"].to_numpy(dtype=np.float64),
            out["sales"].to_numpy(dtype=np.float64),
        )
        return out

    def recommend(
        self,
        fits: list[SeriesFit],
        tft_forecasts: dict[tuple[str, str], float] | None = None,
        lead_time: int = 2,
        service: float = 0.95,
        case_pack: int | None = None,
    ) -> pd.DataFrame:
        """Emit per-(sku, hub) order-up-to quantities ready for downstream PO generation."""
        records: list[dict[str, object]] = []
        for fit in fits:
            tft = tft_forecasts.get((fit.sku, fit.hub)) if tft_forecasts else None
            blended = self.blend_mean(fit.censored_mean, tft_mean=tft)
            qty = self.order_up_to(
                fit.censored_mean,
                fit.r_hat,
                lead_time=lead_time,
                service=service,
                tft_mean=tft,
                case_pack=case_pack,
            )
            records.append(
                {
                    "sku": fit.sku,
                    "hub": fit.hub,
                    "censored_mean": round(fit.censored_mean, 3),
                    "tft_mean": round(float(tft), 3) if tft is not None else None,
                    "blended_mean": round(blended, 3),
                    "r_hat": round(fit.r_hat, 3),
                    "order_up_to": int(qty),
                }
            )
        return pd.DataFrame(records)
