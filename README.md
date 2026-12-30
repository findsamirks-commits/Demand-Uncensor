# Demand-Uncensor

A right-censored likelihood engine (Negative Binomial for unit counts; Hurdle Gamma for normalized continuous sales) for the retail demand an empty shelf hid.

Live app: [demand-uncensor.streamlit.app](https://demand-uncensor.streamlit.app)

A dark store that sells through milk by 10 a.m. records the stock it had, and the ledger stops there. The next replenishment cycle, trained on those sales, can order the same short quantity again. On a sellout day the likelihood uses P(demand ≥ cap). On a day with stock left it uses P(demand = sales).

The mean μ and dispersion r (or Gamma shape k) are fit in NumPy via Nelder-Mead against SciPy's incomplete beta survival function (`betainc`) / upper incomplete gamma (`gammaincc`) and log-gamma (`gammaln`). Two shelf summaries sit beside the fit: the average of units sold, and the average of days that still had stock at the close.

## 1. Real-Data Benchmark: FreshRetailNet-50K (CC BY 4.0)

Validated on **300 real store-product series** (`store_id` × `product_id`) drawn deterministically (`seed = 7`) from series in [Dingdong-Inc/FreshRetailNet-50K](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K) (898 stores across 18 cities) that had **at least 60 in-stock days** (`stock_hour6_22_cnt == 0`). While `99.53%` of non-zero `06:00–22:00` hourly entries are integer multiples of `0.1`, `src.freshretail` measures **`1.99%`** of daily `sale_amount` totals (**`2.07%`** across non-zero days) in the bundled sample as non-integer at the `0.1 = 1` scale, so `src/gamma.py` adapts the likelihood to a **Right-Censored Hurdle Gamma** distribution. We hide real sales behind **simulated Gamma shelf caps** across the first 70% of each series' in-stock days (producing `54.9%` and `19.6%` **simulated stockouts** at `cover = 0.90` and `1.75`), hold out the untouched last 30%, and score all three means with one shared fitted Gamma shape `k_hat`.

> **Real sub-day stockout cross-check ([Stockout-Backtest](https://github.com/findsamirks-commits/Stockout-Backtest)):** Across `5,000` unfiltered `FreshRetailNet-50K` series using real **Donor** hourly stockout schedules, this repo's daily censored NB formula (`Daily censored NB`) scored **WAPE `0.981` / RMSE `6.362`** vs. **`0.512` WAPE / `3.860` RMSE** for fitted closed-hour rates—showing that sub-day stockouts need hourly censoring rather than daily totals alone.

### Tight Cover (`cover = 0.90` · 54.9% masked stockouts)

| | Relative MAE | Relative bias | Unit fill | Cycle service |
| --- | ---: | ---: | ---: | ---: |
| Censored Gamma | 0.091 | +0.026 | 0.970 | 0.905 |
| Sales mean | 0.315 | −0.315 | 0.892 | 0.695 |
| Drop stockouts | 0.381 | −0.381 | 0.848 | 0.627 |

Lost normalized demand: conditional expectation totals **3,577.0** against **3,296.6** actually missed (+8.5%).

### Moderate Cover (`cover = 1.75` · 19.6% masked stockouts)

| | Relative MAE | Relative bias | Unit fill | Cycle service |
| --- | ---: | ---: | ---: | ---: |
| Censored Gamma | 0.035 | +0.009 | 0.971 | 0.903 |
| Sales mean | 0.102 | −0.102 | 0.955 | 0.852 |
| Drop stockouts | 0.161 | −0.161 | 0.937 | 0.818 |

Lost normalized demand: conditional expectation totals **1,113.2** against **1,011.9** actually missed (+10.0%).

---

## 2. Synthetic Panel Benchmark (Negative Binomial Unit Counts)

Synthetic panel, seed 7, 5 SKUs × 3 hubs, 120 days (first 84 fit, last 36 holdout). Order-up-to levels target the 95% quantile of two days of demand. To isolate mean recovery from variance modeling, all three mean estimators are scored with one Negative Binomial quantile and one shared fitted dispersion r per series; a separate Poisson row is shown as a naive-variance reference. Config: `configs/demand.yaml`.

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

Lost units on the fitting window: conditional expectation totals **2,511** against **2,935** actually missed, with **11 of 15** series covered by the 90% Wald interval.

## Run

```bash
pip install -r requirements.txt
python -m src.freshretail          # Real FreshRetailNet-50K (300 series)
python -m src.uncensor             # Synthetic NB panel (seed 7)
streamlit run app/streamlit_app.py
python -m pytest tests -q
```

`python -m src.uncensor --catalog sales.csv --out estimates.csv` scores a file with the columns in `data/README.md`. Do not commit a private extract.

## Layout

| path | role |
| --- | --- |
| `src/nb.py` | SciPy censored NB likelihood, excess demand, service quantile |
| `src/gamma.py` | Right-censored Hurdle Gamma likelihood for normalized continuous sales |
| `src/freshretail.py` | Real `FreshRetailNet-50K` loader & masking benchmark |
| `src/optimize.py` | NumPy Nelder-Mead simplex optimizer |
| `src/fit.py` | Per-series NB mean, dispersion, and Wald interval |
| `src/baselines.py` | Sales mean and in-stock mean |
| `src/eval.py` | Relative error, shared-dispersion unit fill, cycle service, and Poisson baseline |
| `src/bridge.py` | `ReplenishmentBridge` |
| `src/uncensor.py` | CLI (synthetic points + CSV scoring) |
| `app/streamlit_app.py` | Two-tab app: 120-day synthetic panel + `FreshRetailNet-50K` |
| `notebooks/01_uncensor_study.ipynb` | Executed synthetic benchmark & bridge study notebook |
| `notebooks/02_freshretailnet_50k.ipynb` | Executed real-data `FreshRetailNet-50K` benchmark notebook |
| `docs/architecture.md` | NB & Gamma likelihoods, reorder, mesh |

## Mesh

`ReplenishmentBridge.blend_mean` averages a forecast mean from `retail-demand-tft` with `censored_mean` before computing the service quantile. On a sellout day `impute_latent_history` sets `latent_demand` to inventory plus the expected units above it so `Deep-RL-Replenish` can train without stockout truncation. `order_up_to` rounds the two-day quantile up to the case pack.

## License & Attribution

Code licensed under **MIT**. Bundled real-data sample `data/freshretail_sample.parquet` is extracted from **FreshRetailNet-50K** (`Dingdong-Inc/FreshRetailNet-50K`) under **CC BY 4.0**.
