"""FreshRetailNet-50K real-data validation loader and masking benchmark."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.gamma import GammaSeriesFit, fit_gamma_series, gamma_service_quantile

DEFAULT_SAMPLE_PATH = Path(__file__).resolve().parents[1] / "data" / "freshretail_sample.parquet"


def extract_freshretail_sample(
    train_parquet: str | Path,
    out_path: Path = DEFAULT_SAMPLE_PATH,
    n_series: int = 300,
    min_instock_days: int = 60,
    seed: int = 7,
) -> Path:
    """Extract a deterministic stratified sample of predominantly in-stock FreshRetailNet-50K series."""
    train = pd.read_parquet(
        train_parquet,
        columns=["city_id", "store_id", "product_id", "dt", "sale_amount", "stock_hour6_22_cnt"],
    )
    in_counts = train.groupby(["store_id", "product_id"])["stock_hour6_22_cnt"].apply(
        lambda s: int((s == 0).sum())
    )
    eligible = in_counts[in_counts >= int(min_instock_days)].index.to_list()
    rng = np.random.default_rng(int(seed))
    chosen_idx = rng.choice(len(eligible), size=min(int(n_series), len(eligible)), replace=False)
    chosen_keys = [eligible[i] for i in chosen_idx]

    sub = train.set_index(["store_id", "product_id"]).loc[chosen_keys].reset_index()
    instock = sub.loc[sub["stock_hour6_22_cnt"] == 0].copy()
    instock = instock.sort_values(["store_id", "product_id", "dt"]).reset_index(drop=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    instock.to_parquet(out_path, index=False)
    return out_path


def load_freshretail_sample(path: Path = DEFAULT_SAMPLE_PATH) -> pd.DataFrame:
    """Load the CC BY 4.0 FreshRetailNet-50K sample extract (fetching via HF Hub if absent)."""
    if path.exists():
        return pd.read_parquet(path)

    from huggingface_hub import hf_hub_download

    train_path = hf_hub_download(
        repo_id="Dingdong-Inc/FreshRetailNet-50K",
        filename="data/train.parquet",
        repo_type="dataset",
    )
    extract_freshretail_sample(train_path, out_path=path)
    return pd.read_parquet(path)


def run_freshretail_benchmark(
    df: pd.DataFrame | None = None,
    cover: float = 0.90,
    seed: int = 7,
    train_fraction: float = 0.70,
    lead_time: int = 2,
    service: float = 0.95,
) -> tuple[dict[str, float], pd.DataFrame, pd.DataFrame]:
    """Hide true demand behind simulated shelf caps on real in-stock FreshRetailNet-50K days.

    Evaluates Censored Gamma, Sales mean, and Drop stockouts using one shared Gamma shape
    parameter `k_hat` per series on the held-out final 30% of real in-stock days.
    """
    data = df if df is not None else load_freshretail_sample()
    rng = np.random.default_rng(int(seed))

    fits: list[GammaSeriesFit] = []
    fill_rows: list[dict[str, object]] = []

    for (sid, pid), grp in data.groupby(["store_id", "product_id"], sort=True):
        d = grp.sort_values("dt")["sale_amount"].to_numpy(dtype=np.float64)
        cut = int(len(d) * float(train_fraction))
        d_tr, d_te = d[:cut], d[cut:]
        mu_true_tr = float(np.mean(d_tr)) if d_tr.size else 0.0
        if mu_true_tr <= 0.05 or d_te.size < max(int(lead_time) * 2, 4):
            continue

        cap = np.maximum(
            0.05,
            np.round(rng.gamma(shape=6.0, scale=(float(cover) * mu_true_tr) / 6.0, size=d_tr.size), 2),
        )
        out = d_tr >= cap
        obs = np.minimum(d_tr, cap)
        lost_true = float(np.sum(np.maximum(d_tr[out] - cap[out], 0.0)))

        fit = fit_gamma_series(
            sales=obs,
            cap=cap,
            stockout=out,
            store_id=int(sid),
            product_id=int(pid),
            mu_true=mu_true_tr,
            lost_units_true=lost_true,
        )
        fits.append(fit)

        step = int(max(lead_time, 1))
        n_win = d_te.size // step
        if n_win == 0:
            continue
        wins = d_te[: n_win * step].reshape(n_win, step).sum(axis=1)
        total_dem = float(np.sum(wins))

        for name, est_mean in [
            ("Censored Gamma", fit.censored_mean),
            ("Sales mean", fit.sales_mean),
            ("Drop stockouts", fit.drop_mean),
        ]:
            lvl = gamma_service_quantile(
                est_mean,
                fit.k_hat,
                pi_pos=fit.pi_pos,
                lead_time=step,
                service=service,
            )
            served = np.minimum(wins, lvl)
            fill_rows.append(
                {
                    "store_id": int(sid),
                    "product_id": int(pid),
                    "estimator": name,
                    "order_up_to": lvl,
                    "unit_fill": float(np.sum(served) / total_dem) if total_dem > 0 else 1.0,
                    "cycle_service": float(np.mean(wins <= lvl)),
                }
            )

    series_df = pd.DataFrame(
        [
            {
                "store_id": f.store_id,
                "product_id": f.product_id,
                "mu_true": f.mu_true,
                "censored_mean": f.censored_mean,
                "sales_mean": f.sales_mean,
                "drop_mean": f.drop_mean,
                "k_hat": f.k_hat,
                "stockout_rate": f.stockout_rate,
                "lost_units_est": f.lost_units_est,
                "lost_units_true": f.lost_units_true,
            }
            for f in fits
        ]
    )
    fills_df = pd.DataFrame(fill_rows)

    mu_true_arr = series_df["mu_true"].to_numpy(dtype=np.float64)
    rel_c = (series_df["censored_mean"].to_numpy(dtype=np.float64) - mu_true_arr) / mu_true_arr
    rel_s = (series_df["sales_mean"].to_numpy(dtype=np.float64) - mu_true_arr) / mu_true_arr
    rel_d = (series_df["drop_mean"].to_numpy(dtype=np.float64) - mu_true_arr) / mu_true_arr

    total_days = sum(f.n_days for f in fits)
    total_out = sum(f.n_stockouts for f in fits)
    raw_amounts = data["sale_amount"].to_numpy(dtype=np.float64)
    scaled_amounts = raw_amounts * 10.0
    non_int_mask = ~np.isclose(scaled_amounts, np.round(scaled_amounts), atol=1e-4)
    nonzero_amt_mask = raw_amounts > 0.0
    non_int_all = float(np.mean(non_int_mask)) if raw_amounts.size > 0 else 0.0
    non_int_nz = float(np.mean(non_int_mask[nonzero_amt_mask])) if np.any(nonzero_amt_mask) else 0.0
    metrics = {
        "n_series": int(len(fits)),
        "stockout_rate": float(total_out / total_days) if total_days > 0 else 0.0,
        "non_integer_share": non_int_all,
        "non_integer_nonzero_share": non_int_nz,
        "censored_mae": float(np.mean(np.abs(rel_c))),
        "censored_bias": float(np.mean(rel_c)),
        "sales_mae": float(np.mean(np.abs(rel_s))),
        "sales_bias": float(np.mean(rel_s)),
        "drop_mae": float(np.mean(np.abs(rel_d))),
        "drop_bias": float(np.mean(rel_d)),
        "lost_units_est": float(series_df["lost_units_est"].sum()),
        "lost_units_true": float(series_df["lost_units_true"].sum()),
    }
    return metrics, series_df, fills_df


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="FreshRetailNet-50K Real-Data Demand-Uncensor Benchmark")
    parser.add_argument("--seed", type=int, default=7, help="Random seed for cap simulation.")
    parser.add_argument("--refresh-sample", type=Path, default=None, help="Path to full train.parquet to rebuild sample.")
    args = parser.parse_args(argv)

    if args.refresh_sample is not None:
        out = extract_freshretail_sample(args.refresh_sample, seed=args.seed)
        print(f"Extracted sample to {out}")

    df = load_freshretail_sample()
    for cover in (0.90, 1.75):
        metrics, _, fills = run_freshretail_benchmark(df, cover=cover, seed=args.seed)
        by_est = fills.groupby("estimator")[["unit_fill", "cycle_service"]].mean()
        print(
            f"=== FreshRetailNet-50K ({metrics['n_series']} series, cover={cover:.2f}, "
            f"stockouts={metrics['stockout_rate']:.1%}, non-int daily={metrics['non_integer_share']:.2%} all / "
            f"{metrics['non_integer_nonzero_share']:.2%} non-zero) ==="
        )
        print(
            f"Lost normalized demand: estimated {metrics['lost_units_est']:,.1f} vs "
            f"actual {metrics['lost_units_true']:,.1f}"
        )
        print(f"{'Estimator':<18} {'Rel MAE':>9} {'Rel Bias':>10} {'Unit Fill':>11} {'Cycle Svc':>11}")
        for name, mae, bias in [
            ("Censored Gamma", metrics["censored_mae"], metrics["censored_bias"]),
            ("Sales mean", metrics["sales_mae"], metrics["sales_bias"]),
            ("Drop stockouts", metrics["drop_mae"], metrics["drop_bias"]),
        ]:
            uf = float(by_est.loc[name, "unit_fill"])
            cs = float(by_est.loc[name, "cycle_service"])
            print(f"{name:<18} {mae:>9.3f} {bias:>+10.3f} {uf:>11.3f} {cs:>11.3f}")
        print()


if __name__ == "__main__":
    main()
