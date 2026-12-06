# Time Series Breakdown of Retail Sales

Exploratory time series analysis of Walmart weekly store sales: trend, seasonality, revenue by product and region, and a simple forecasting back-test.

![cover](outputs/linkedin_cover.png)

## Questions answered
- How do sales trend over time, and what do moving averages reveal beyond the noise?
- How strong is the seasonality, and which months drive it?
- Which departments (products) and store types (regions) generate the revenue, and how has that mix changed?
- Which simple forecasting method works best on a hold-out period?

## Dataset
[Walmart Recruiting - Store Sales Forecasting (Kaggle)](https://www.kaggle.com/c/walmart-recruiting-store-sales-forecasting/data)

| Field | Used as |
|---|---|
| `Date`, `Weekly_Sales` | Time series (aggregated to monthly) |
| `Dept` | "Product" |
| `Store`, `Type` (from `stores.csv`) | "Region" |

Download `train.csv` and `stores.csv` into `data/`. The files are git-ignored. If they are missing, the script runs on synthetic data with the same schema so you can test the pipeline.

## Run it
```bash
pip install -r requirements.txt
python retail_timeseries.py          # saves charts to outputs/
python make_linkedin_cover.py        # optional: builds a combined cover image
```

## Methods
- **Cleaning:** drop non-positive weekly sales (returns), aggregate weekly to monthly (`MS`).
- **Trend:** 3- and 6-month rolling means.
- **Seasonality:** multiplicative decomposition (`statsmodels`, period = 12), seasonal index by calendar month (value / centred 12-month mean), year-over-year overlay, department x month heatmap.
- **Breakdowns:** stacked revenue and share by store type, top stores, top 8 departments over time.
- **Forecasting:** last 6 months held out. Compared 3-month rolling mean, seasonal naive, simple exponential smoothing, and Holt-Winters (additive trend, multiplicative seasonality). Scored by MAPE; the winner is refit on all data to forecast the next 6 months.

## Outputs
| File | Content |
|---|---|
| `01_trend_moving_avg.png` | Monthly sales + moving averages |
| `02_decomposition.png` | Trend / seasonal / residual |
| `03_seasonal_index.png` | Seasonal index by month |
| `04_yoy_overlay.png` | Year-over-year comparison |
| `05_by_region.png` | Revenue by store type |
| `06_top_stores.png` | Top 10 stores |
| `07_top_departments.png` | Top 8 departments over time |
| `08_dept_seasonality_heatmap.png` | Seasonality by department |
| `09_forecast_backtest.png` | Forecast methods vs actuals |
| `10_forecast_next6.png` | 6-month forecast |

## Key findings
> Fill in after running on the real data, e.g. peak month, strongest seasonal months, share of revenue by store type, best forecasting method and its MAPE.

## Limitations
- The data covers only Feb 2010 - Oct 2012 (about 33 months, two full Decembers), so seasonal estimates are rough and the 12-month models have little history.
- Holidays and promotions (`features.csv`: markdowns, CPI, fuel price, etc.) are not modelled.
- Forecasts are for total sales only, not per store or department.

## Possible extensions
SARIMA / Prophet, per-department forecasts, holiday and markdown regressors, prediction intervals.

## License
MIT
