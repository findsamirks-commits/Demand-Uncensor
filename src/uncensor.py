"""CLI entrypoint for running the synthetic benchmark or scoring a dark-store sales CSV."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from src.bridge import ReplenishmentBridge
from src.data import load_catalog, make_panel
from src.eval import fill_from_fits, recovery
from src.fit import fit_panel, fits_frame

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "demand.yaml"


def _load_config(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def run_benchmark(
    config_path: Path = DEFAULT_CONFIG,
    cover_override: float | None = None,
) -> tuple[dict[str, float], pd.DataFrame, pd.DataFrame]:
    """Run the reproducible synthetic benchmark defined in configs/demand.yaml."""
    cfg = _load_config(config_path)
    seed = int(cfg.get("seed", 7))
    data_cfg = cfg.get("data", {})
    days = int(data_cfg.get("days", 120))
    train_frac = float(data_cfg.get("train_fraction", 0.70))
    cover = float(cover_override if cover_override is not None else data_cfg.get("cover", 0.85))
    skus = data_cfg.get("skus", ["Milk-1L", "Curd-400g", "Paneer-200g", "Bread-400g", "Eggs-6pc"])
    hubs = data_cfg.get("hubs", ["Gurgaon-01", "Noida-02", "Bengaluru-03"])

    model_cfg = cfg.get("model", {})
    opt_cfg = cfg.get("optimizer", {})
    eval_cfg = cfg.get("eval", {})
    confidence = float(model_cfg.get("confidence", 0.90))
    max_iter = int(opt_cfg.get("max_iter", 400))
    lead_time = int(eval_cfg.get("lead_time", 2))
    service = float(eval_cfg.get("service", 0.95))

    panel = make_panel(days=days, cover=cover, seed=seed, skus=skus, hubs=hubs)
    cut = int(days * train_frac)
    fits = fit_panel(panel.loc[panel["day"] < cut], confidence=confidence, max_iter=max_iter)
    table = fits_frame(fits)
    metrics = recovery(fits)
    fills = fill_from_fits(panel, fits, lead_time=lead_time, service=service, cut=cut)
    return metrics, table, fills


def _print_benchmark(label: str, metrics: dict[str, float], fills: pd.DataFrame) -> None:
    fill_summary = fills.groupby("estimator")[["unit_fill", "cycle_service"]].mean()

    print(f"=== Demand-Uncensor Benchmark ({label}) ===")
    print(
        f"Stockouts in fit window: {metrics['stockout_rate']:.1%} | "
        f"90% Wald coverage: {metrics['interval_hits']}/{metrics['series_count']} "
        f"({metrics['interval_coverage']:.1%})"
    )
    print(
        f"Lost units (fit window): estimated {metrics['lost_units_est']:,.0f} vs "
        f"actual {metrics['lost_units_true']:,.0f}"
    )
    print()
    print(f"{'Estimator':<22} {'Rel MAE':>9} {'Rel Bias':>10} {'Unit Fill':>11} {'Cycle Svc':>11}")
    rows = [
        ("Censored NB", metrics["censored_mae"], metrics["censored_bias"]),
        ("Sales mean", metrics["sales_mae"], metrics["sales_bias"]),
        ("Drop stockouts", metrics["drop_mae"], metrics["drop_bias"]),
        ("Sales mean (Poisson)", metrics["sales_mae"], metrics["sales_bias"]),
    ]
    for name, mae, bias in rows:
        if name not in fill_summary.index:
            continue
        u_fill = float(fill_summary.loc[name, "unit_fill"])
        c_serv = float(fill_summary.loc[name, "cycle_service"])
        print(f"{name:<22} {mae:>9.3f} {bias:>+10.3f} {u_fill:>11.3f} {c_serv:>11.3f}")
    print()


def score_catalog(
    catalog_path: Path,
    out_path: Path,
    config_path: Path = DEFAULT_CONFIG,
    case_pack: int | None = None,
) -> pd.DataFrame:
    """Uncensor an external CSV ledger and write per-(sku, hub) estimates to CSV."""
    cfg = _load_config(config_path)
    model_cfg = cfg.get("model", {})
    opt_cfg = cfg.get("optimizer", {})
    eval_cfg = cfg.get("eval", {})
    bridge_cfg = cfg.get("bridge", {})

    df = load_catalog(catalog_path)
    fits = fit_panel(
        df,
        confidence=float(model_cfg.get("confidence", 0.90)),
        max_iter=int(opt_cfg.get("max_iter", 400)),
    )
    table = fits_frame(fits)

    pack = int(case_pack if case_pack is not None else bridge_cfg.get("case_pack", 6))
    bridge = ReplenishmentBridge(
        tft_weight=float(bridge_cfg.get("tft_weight", 0.50)),
        case_pack=pack,
    )
    tft_map: dict[tuple[str, str], float] = {}
    if "tft_mean" in df.columns:
        for (sku, hub), grp in df.groupby(["sku", "hub"]):
            vals = pd.to_numeric(grp["tft_mean"], errors="coerce").dropna()
            if not vals.empty:
                tft_map[(str(sku), str(hub))] = float(vals.iloc[-1])

    rec = bridge.recommend(
        fits,
        tft_forecasts=tft_map or None,
        lead_time=int(eval_cfg.get("lead_time", 2)),
        service=float(eval_cfg.get("service", 0.95)),
        case_pack=pack,
    )
    merged = table.merge(rec[["sku", "hub", "tft_mean", "blended_mean", "order_up_to"]], on=["sku", "hub"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out_path, index=False)
    return merged


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Demand-Uncensor: Recover true demand from censored sales.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Path to YAML config file.")
    parser.add_argument("--cover", type=float, default=None, help="Optional single cover fraction to run.")
    parser.add_argument("--catalog", type=Path, default=None, help="Input sales CSV ledger to uncensor.")
    parser.add_argument("--out", type=Path, default=Path("estimates.csv"), help="Output CSV path.")
    parser.add_argument("--case-pack", type=int, default=None, help="Override case-pack multiple.")
    args = parser.parse_args(argv)

    if args.catalog is not None:
        out_df = score_catalog(
            args.catalog,
            args.out,
            config_path=args.config,
            case_pack=args.case_pack,
        )
        print(f"Wrote {len(out_df)} uncensored series estimates to {args.out}")
        return

    cfg = _load_config(args.config)
    data_cfg = cfg.get("data", {})
    if args.cover is not None:
        metrics, _, fills = run_benchmark(config_path=args.config, cover_override=args.cover)
        _print_benchmark(f"cover={args.cover:.2f}", metrics, fills)
        return

    tight_cover = float(data_cfg.get("cover", 0.85))
    mod_cover = float(data_cfg.get("moderate_cover", 1.40))
    for cover in (tight_cover, mod_cover):
        metrics, _, fills = run_benchmark(config_path=args.config, cover_override=cover)
        _print_benchmark(f"cover={cover:.2f}", metrics, fills)


if __name__ == "__main__":
    main()
