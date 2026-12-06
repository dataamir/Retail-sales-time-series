"""
Time Series Breakdown of Retail Sales (Walmart Sales Forecasting, Kaggle)

Data: https://www.kaggle.com/c/walmart-recruiting-store-sales-forecasting/data
Put train.csv and stores.csv in ./data/ . If they are missing, a synthetic
dataset with the same schema is generated so the script still runs.

Mapping: "product" = Dept, "region" = Store Type (A/B/C) and Store.
Run:  pip install pandas numpy matplotlib statsmodels
      python retail_timeseries.py     -> figures saved to ./outputs/
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.holtwinters import ExponentialSmoothing, SimpleExpSmoothing

DATA, OUT = "data", "outputs"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.alpha": .25})
money = mtick.FuncFormatter(lambda x, _: f"${x/1e6:.0f}M")

# ---------------------------------------------------------------- 1. LOAD
def synthetic():
    rng = np.random.default_rng(0)
    weeks = pd.date_range("2010-02-05", "2012-10-26", freq="7D")
    rows = []
    for store in range(1, 16):
        for dept in range(1, 21):
            base = rng.uniform(5e3, 4e4) * (1 + dept / 15)
            for d in weeks:
                season = 1 + .15 * np.sin(2 * np.pi * (d.dayofyear - 90) / 365)
                xmas = 1.8 if (d.month == 12 and d.day >= 15) else 1
                trend = 1 + .0015 * (d - weeks[0]).days / 7
                rows.append((store, dept, d, base * season * xmas * trend * rng.normal(1, .08)))
    train = pd.DataFrame(rows, columns=["Store", "Dept", "Date", "Weekly_Sales"])
    stores = pd.DataFrame({"Store": range(1, 16), "Type": rng.choice(list("ABC"), 15, p=[.5, .35, .15])})
    return train, stores

if os.path.exists(f"{DATA}/train.csv") and os.path.exists(f"{DATA}/stores.csv"):
    train = pd.read_csv(f"{DATA}/train.csv", parse_dates=["Date"])
    stores = pd.read_csv(f"{DATA}/stores.csv")
    print("Loaded Kaggle data")
else:
    train, stores = synthetic()
    print("Kaggle files not found -> using synthetic data")

df = train.merge(stores[["Store", "Type"]], on="Store")
df = df[df["Weekly_Sales"] > 0]               # drop returns/negative weeks
df["Month"] = df["Date"].dt.to_period("M").dt.to_timestamp()

# ---------------------------------------------------------------- 2. MONTHLY SERIES
monthly = df.groupby("Month")["Weekly_Sales"].sum()
monthly.index.freq = "MS"
print(f"\n{len(monthly)} months: {monthly.index.min():%b %Y} -> {monthly.index.max():%b %Y}")

# ---------------------------------------------------------------- 3. TREND + MOVING AVERAGES
fig, ax = plt.subplots(figsize=(11, 5))
ax.plot(monthly, marker="o", ms=3, lw=1.2, label="Monthly sales", color="#9aa5b1")
ax.plot(monthly.rolling(3).mean(), lw=2, label="3-mo moving avg", color="#1f77b4")
ax.plot(monthly.rolling(6).mean(), lw=2, label="6-mo moving avg", color="#d62728")
ax.yaxis.set_major_formatter(money)
ax.set(title="Total monthly sales with moving averages")
ax.legend(); fig.tight_layout(); fig.savefig(f"{OUT}/01_trend_moving_avg.png"); plt.close()

# ---------------------------------------------------------------- 4. DECOMPOSITION
if len(monthly) >= 24:
    dec = seasonal_decompose(monthly, model="multiplicative", period=12)
    fig = dec.plot(); fig.set_size_inches(10, 8)
    fig.suptitle("Multiplicative decomposition (trend x seasonal x residual)", y=1.0)
    fig.tight_layout(); fig.savefig(f"{OUT}/02_decomposition.png"); plt.close()

# ---------------------------------------------------------------- 5. SEASONAL PATTERN
seas = (monthly / monthly.rolling(12, center=True, min_periods=6).mean()).groupby(monthly.index.month).mean()
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.bar(seas.index, seas.values, color=np.where(seas.values >= 1, "#2a9d8f", "#e76f51"))
ax.axhline(1, color="k", lw=.8)
ax.set_xticks(range(1, 13)); ax.set_xticklabels(["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"])
ax.set(title="Seasonal index by calendar month (1.0 = average)", ylabel="Index")
fig.tight_layout(); fig.savefig(f"{OUT}/03_seasonal_index.png"); plt.close()

# Year-over-year overlay
fig, ax = plt.subplots(figsize=(9, 4.5))
for yr, g in monthly.groupby(monthly.index.year):
    ax.plot(g.index.month, g.values, marker="o", label=str(yr))
ax.set_xticks(range(1, 13)); ax.yaxis.set_major_formatter(money)
ax.set(title="Year-over-year overlay", xlabel="Month"); ax.legend()
fig.tight_layout(); fig.savefig(f"{OUT}/04_yoy_overlay.png"); plt.close()

# ---------------------------------------------------------------- 6. BREAKDOWN BY REGION
by_type = df.pivot_table(index="Month", columns="Type", values="Weekly_Sales", aggfunc="sum")
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
axes[0].stackplot(by_type.index, by_type.T.values, labels=by_type.columns, alpha=.85)
axes[0].yaxis.set_major_formatter(money); axes[0].legend(title="Store type", loc="upper left")
axes[0].set_title("Revenue by store type")
(by_type.div(by_type.sum(axis=1), axis=0) * 100).plot(ax=axes[1], lw=2)
axes[1].set(title="Share of revenue (%)", xlabel=""); 
fig.tight_layout(); fig.savefig(f"{OUT}/05_by_region.png"); plt.close()

by_store = df.groupby("Store")["Weekly_Sales"].sum().sort_values(ascending=False).head(10)
fig, ax = plt.subplots(figsize=(8, 4.5))
by_store.sort_values().plot.barh(ax=ax, color="#264653"); ax.xaxis.set_major_formatter(money)
ax.set(title="Top 10 stores by total revenue", ylabel="Store")
fig.tight_layout(); fig.savefig(f"{OUT}/06_top_stores.png"); plt.close()

# ---------------------------------------------------------------- 7. BREAKDOWN BY PRODUCT (DEPT)
top_depts = df.groupby("Dept")["Weekly_Sales"].sum().nlargest(8).index
by_dept = df[df.Dept.isin(top_depts)].pivot_table(index="Month", columns="Dept", values="Weekly_Sales", aggfunc="sum")
fig, ax = plt.subplots(figsize=(11, 5))
by_dept.plot(ax=ax, lw=1.8, colormap="tab10"); ax.yaxis.set_major_formatter(money)
ax.set(title="Monthly revenue: top 8 departments", xlabel=""); ax.legend(title="Dept", ncol=2)
fig.tight_layout(); fig.savefig(f"{OUT}/07_top_departments.png"); plt.close()

# Heatmap: dept x month-of-year (row-normalised) shows each product's seasonality
hm = (df[df.Dept.isin(df.groupby("Dept")["Weekly_Sales"].sum().nlargest(20).index)]
      .assign(M=lambda d: d.Date.dt.month)
      .pivot_table(index="Dept", columns="M", values="Weekly_Sales", aggfunc="mean"))
hm = hm.div(hm.mean(axis=1), axis=0)
fig, ax = plt.subplots(figsize=(10, 6))
im = ax.imshow(hm.values, aspect="auto", cmap="RdYlGn", vmin=.6, vmax=1.6)
ax.set_xticks(range(12)); ax.set_xticklabels(range(1, 13)); ax.set_yticks(range(len(hm))); ax.set_yticklabels(hm.index)
ax.set(title="Seasonality by department (avg weekly sales vs dept average)", xlabel="Month", ylabel="Dept")
ax.grid(False); fig.colorbar(im); fig.tight_layout(); fig.savefig(f"{OUT}/08_dept_seasonality_heatmap.png"); plt.close()

# ---------------------------------------------------------------- 8. FORECASTING (bonus)
H = 6
train_s, test_s = monthly.iloc[:-H], monthly.iloc[-H:]

def mape(y, f): return float(np.mean(np.abs((y.values - np.asarray(f)) / y.values)) * 100)

fc = {}
fc["Rolling mean (3)"]    = np.repeat(train_s.rolling(3).mean().iloc[-1], H)
fc["Seasonal naive"]      = train_s.iloc[-12:-12 + H].values if len(train_s) >= 12 else np.repeat(train_s.mean(), H)
fc["Simple exp. smooth."] = SimpleExpSmoothing(train_s, initialization_method="estimated").fit().forecast(H).values
if len(train_s) >= 24:
    fc["Holt-Winters"] = ExponentialSmoothing(train_s, trend="add", seasonal="mul",
                                              seasonal_periods=12, initialization_method="estimated").fit().forecast(H).values

scores = pd.Series({k: mape(test_s, v) for k, v in fc.items()}).sort_values()
print("\nHold-out MAPE (last 6 months):\n", scores.round(1).astype(str) + "%")

fig, ax = plt.subplots(figsize=(11, 5))
ax.plot(monthly, color="k", lw=1.5, label="Actual")
for k, v in fc.items():
    ax.plot(test_s.index, v, ls="--", marker="o", ms=3, label=f"{k} ({scores[k]:.1f}% MAPE)")
ax.axvline(test_s.index[0], color="grey", ls=":"); ax.yaxis.set_major_formatter(money)
ax.set(title="Forecast back-test on last 6 months"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(f"{OUT}/09_forecast_backtest.png"); plt.close()

# Final forecast: next 6 months with the best model, refit on all data
best = scores.index[0]
if best == "Holt-Winters":
    model = ExponentialSmoothing(monthly, trend="add", seasonal="mul", seasonal_periods=12, initialization_method="estimated").fit()
    future = model.forecast(H)
elif best == "Simple exp. smooth.":
    future = SimpleExpSmoothing(monthly, initialization_method="estimated").fit().forecast(H)
elif best == "Seasonal naive":
    future = pd.Series(monthly.iloc[-12:-12 + H].values,
                       index=pd.date_range(monthly.index[-1] + pd.offsets.MonthBegin(), periods=H, freq="MS"))
else:
    idx = pd.date_range(monthly.index[-1] + pd.offsets.MonthBegin(), periods=H, freq="MS")
    future = pd.Series(np.repeat(monthly.rolling(3).mean().iloc[-1], H), index=idx)
fig, ax = plt.subplots(figsize=(11, 5))
ax.plot(monthly, color="k", label="History"); ax.plot(future, color="#d62728", marker="o", ls="--", label=f"Forecast ({best})")
ax.yaxis.set_major_formatter(money); ax.set(title="6-month forecast"); ax.legend()
fig.tight_layout(); fig.savefig(f"{OUT}/10_forecast_next6.png"); plt.close()

# ---------------------------------------------------------------- 9. SUMMARY
print(f"\nBest model: {best}")
print(f"Peak month: {monthly.idxmax():%b %Y} (${monthly.max()/1e6:.1f}M)")
print(f"Strongest seasonal month: {seas.idxmax()} (index {seas.max():.2f}); weakest: {seas.idxmin()} ({seas.min():.2f})")
print(f"Figures saved in ./{OUT}/")
