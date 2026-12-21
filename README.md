# Demand-Uncensor

A censored negative binomial for the sales an empty shelf hid.

Live app: [demand-uncensor.streamlit.app](https://demand-uncensor.streamlit.app)

A dark store that sells through milk by 10 a.m. records the stock it had, and the ledger stops there. The next replenishment cycle, trained on those sales, can order the same short quantity again. On a sellout day the likelihood uses P(demand ≥ inventory). On a day with stock left it uses P(demand = sales).

The mean μ and dispersion r are fit by Nelder-Mead. Variance is μ + μ² / r. Two shelf summaries sit beside the fit: the average of units sold, and the average of days that still had stock at the close.

## Benchmark

Synthetic panel, seed 7, 5 SKUs × 3 hubs, 120 days. Inventory is a Poisson draw centered at 85% of the true mean. The fit uses the first 84 days. Holdout demand is the last 36. Config: `configs/demand.yaml`.

| | Relative MAE | Relative bias | Unit fill | Cycle service |
| --- | ---: | ---: | ---: | ---: |
| Censored NB | 0.090 | +0.023 | 0.972 | 0.930 |
| Sales mean | 0.292 | −0.292 | 0.797 | 0.467 |
| Drop stockouts | 0.417 | −0.417 | 0.707 | 0.326 |

Stockouts are 58.4% of the fitting window. On this seed the sales mean is below the true mean on all 15 series, and dropping the sellout days sits lower still. The order-up-to level is the 95% quantile of two days of demand. Unit fill is demand served. Cycle service is the share of those two-day windows the level covered. The censored level lands at 93.0% cycle service against the 95% target.

Lost units on the fitting window: the conditional expectation totals 10,059 against 9,034 units the shelf actually missed. A nominal 90% Wald interval covers the true mean in 13 of 15 series.

The figure is from this synthetic panel. A live ledger has a messier inventory process. The comparison is the same one: the sellout is a lower bound, and the days that stayed in stock are the low-demand days.

## Run

```bash
pip install -r requirements.txt
python -m src.uncensor
streamlit run app/streamlit_app.py
python -m pytest tests -q
```

`python -m src.uncensor --catalog sales.csv --out estimates.csv` scores a file with the columns in `data/README.md`. Do not commit a live extract.

## Layout

| path | role |
| --- | --- |
| `src/nb.py` | Censored log-likelihood, excess demand, service quantile |
| `src/optimize.py` | Nelder-Mead |
| `src/fit.py` | Per series mean, dispersion, and Wald interval |
| `src/baselines.py` | Sales mean and in-stock mean |
| `src/eval.py` | Relative error, unit fill, cycle service |
| `src/bridge.py` | `ReplenishmentBridge` |
| `src/uncensor.py` | CLI |
| `app/streamlit_app.py` | Cover slider and the three means |
| `docs/architecture.md` | Likelihood, reorder, mesh |

## Mesh

A forecast mean from retail-demand-tft can be averaged with the censored mean before the quantile. On a sellout day `latent_demand` is inventory plus the expected units above it. Deep-RL-Replenish can read that history. `order_up_to` rounds the two-day quantile up to the case pack.

## License

MIT.
