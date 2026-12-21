# Dark-Store Sales Ledger CSV Contract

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

Do not commit a live extract. `data/*.csv` and `estimates.csv` are gitignored.
