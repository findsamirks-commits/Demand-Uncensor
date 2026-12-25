# Demand-Uncensor

A censored negative binomial for the sales an empty shelf hid.

Live app: [demand-uncensor.streamlit.app](https://demand-uncensor.streamlit.app)

A dark store that sells through milk by 10 a.m. records the stock it had, and the ledger stops there. The next replenishment cycle, trained on those sales, can order the same short quantity again. On a sellout day the likelihood uses P(demand ≥ inventory). On a day with stock left it uses P(demand = sales).

The mean μ and dispersion r are fit in NumPy via Nelder-Mead against SciPy's regularized incomplete beta survival function (`betainc`) and log-gamma PMF (`gammaln`). Variance is μ + μ² / r. Two shelf summaries sit beside the fit: the average of units sold, and the average of days that still had stock at the close.

## Benchmark

Synthetic panel, seed 7, 5 SKUs × 3 hubs, 120 days. The fit uses the first 84 days. Holdout demand is the last 36. Order-up-to levels target the 95% quantile of two days of demand. To isolate mean recovery from variance modeling, all three mean estimators are scored with one Negative Binomial quantile and one shared fitted dispersion r per series; a separate Poisson row is shown as a naive-variance reference. Config: `configs/demand.yaml`.

### Heavy Stockouts (`cover = 0.85` · 58.4% stockout days)

| | Relative MAE | Relative bias | Unit fill | Cycle service |
| --- | ---: | ---: | ---: | ---: |
| Censored NB | 0.090 | +0.023 | 0.972 | 0.930 |
| Sales mean | 0.292 | −0.292 | 0.908 | 0.715 |
| Drop stockouts | 0.417 | −0.417 | 0.833 | 0.537 |
| Sales mean (Poisson) | 0.292 | −0.292 | 0.797 | 0.467 |

Lost units on the fitting window: conditional expectation totals **10,059** against **9,034** units the shelf actually missed (+11.3%). A nominal 90% Wald interval covers the true mean in **13 of 15** series. Under shared NB dispersion, uncensoring the mean lifts two-day holdout cycle service from **71.5% → 93.0%** (+21.5 pts vs. the 95% target), while the naive Poisson variance policy drops further to **46.7%**.

### Moderate Stockouts (`cover = 1.40` · 21.3% stockout days)

| | Relative MAE | Relative bias | Unit fill | Cycle service |
| --- | ---: | ---: | ---: | ---: |
| Censored NB | 0.061 | −0.014 | 0.974 | 0.893 |
| Sales mean | 0.100 | −0.099 | 0.964 | 0.863 |
| Drop stockouts | 0.198 | −0.198 | 0.940 | 0.785 |
| Sales mean (Poisson) | 0.100 | −0.099 | 0.890 | 0.663 |

Lost units on the fitting window: conditional expectation totals **2,511** against **2,935** actually missed, with **11 of 15** series covered by the 90% Wald interval. Even when only one day in five stocks out, raw sales mean under-predicts demand by ~10%, and dropping sellout days cuts nearly 20% off the mean.

The figures are from these synthetic panels. A live ledger has a messier inventory process. The comparison is the same one: the sellout is a lower bound, and the days that stayed in stock are the low-demand days.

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
| `src/nb.py` | SciPy censored NB likelihood, excess demand, service quantile |
| `src/optimize.py` | NumPy Nelder-Mead simplex optimizer |
| `src/fit.py` | Per-series mean, dispersion, and Wald interval |
| `src/baselines.py` | Sales mean and in-stock mean |
| `src/eval.py` | Relative error, shared-dispersion unit fill, cycle service, and Poisson baseline |
| `src/bridge.py` | `ReplenishmentBridge` |
| `src/uncensor.py` | CLI (two operating points + CSV scoring) |
| `app/streamlit_app.py` | Interactive 120-day study, latent demand, and case-packed `order_up_to` |
| `notebooks/01_uncensor_study.ipynb` | Executed benchmark & bridge study notebook |
| `docs/architecture.md` | Likelihood, reorder, mesh |

## Mesh

`ReplenishmentBridge.blend_mean` averages a forecast mean from `retail-demand-tft` with `censored_mean` before computing the service quantile. On a sellout day `impute_latent_history` sets `latent_demand` to inventory plus the expected units above it so `Deep-RL-Replenish` can train without stockout truncation. `order_up_to` rounds the two-day quantile up to the case pack.

## License

MIT.
