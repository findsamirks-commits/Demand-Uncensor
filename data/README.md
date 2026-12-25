# Dark-Store Sales Ledger CSV Contract & FreshRetailNet-50K Sample

`python -m src.uncensor --catalog sales.csv --out estimates.csv` scores a CSV with the following columns:

| Column | Type | Required | Description |
| --- | --- | --- | --- |
| `sku` | str | Yes | SKU identifier (e.g. `Milk-1L`) |
| `hub` | str | Yes | Dark-store hub identifier (e.g. `Gurgaon-01`) |
| `sales` | int | Yes | Units sold during the day (`0 <= sales <= inventory`) |
| `inventory` | int | Yes | Opening sellable units available on shelf |
| `day` | int | No | Sequential day index per `(sku, hub)`; auto-numbered if omitted |
| `stockout` | bool/int | No | Explicit sellout flag (`True`/`1` if shelf hit zero); inferred from `closing_stock <= 0` or `sales >= inventory` if omitted |
| `closing_stock` | int | No | End-of-day remaining stock (`stockout` inferred as `closing_stock <= 0` if `stockout` is omitted) |
| `tft_mean` | float | No | Optional daily mean forecast from `retail-demand-tft` for `ReplenishmentBridge` blending |

## Real-World Dataset Attribution (`freshretail_sample.parquet`)

`data/freshretail_sample.parquet` is a 300-series in-stock subset extracted deterministically (`seed = 7`) from **FreshRetailNet-50K** (`Dingdong-Inc/FreshRetailNet-50K`, 50,000 store-product series across 898 stores in 18 cities), licensed under **Creative Commons Attribution 4.0 International (CC BY 4.0)**. Re-extract from full `train.parquet` via:

```bash
python -m src.freshretail --refresh-sample path/to/train.parquet
```

Do not commit a private extract. `data/*.csv` and `estimates.csv` are gitignored.
