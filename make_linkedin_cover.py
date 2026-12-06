"""Builds a 1200x627-ratio cover image (for LinkedIn / README) from the charts in ./outputs.
Run retail_timeseries.py first.   Usage: python make_linkedin_cover.py [--sample]"""
import sys
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

panels = [("01_trend_moving_avg.png", "Trend & moving averages"),
          ("03_seasonal_index.png", "Seasonal index by month"),
          ("07_top_departments.png", "Revenue by product (top departments)"),
          ("09_forecast_backtest.png", "Forecast back-test")]

fig = plt.figure(figsize=(12, 6.27), dpi=200, facecolor="#0f172a")
fig.text(.03, .93, "Time Series Breakdown of Retail Sales", color="white", fontsize=22, weight="bold", va="center")
fig.text(.03, .875, "Trend  |  Seasonality  |  Revenue by product & region  |  Forecasting",
         color="#94a3b8", fontsize=11, va="center")
if "--sample" in sys.argv:
    fig.text(.97, .93, "SAMPLE DATA", color="#f59e0b", fontsize=10, weight="bold", ha="right", va="center")

pos = [(.03, .48), (.515, .48), (.03, .10), (.515, .10)]
for (f, t), (x, y) in zip(panels, pos):
    ax = fig.add_axes([x, y, .455, .31], facecolor="white")
    ax.imshow(mpimg.imread(f"outputs/{f}"), aspect="auto"); ax.axis("off")
    ax.set_title(t, color="white", fontsize=9, loc="left", pad=3)
fig.text(.03, .025, "Python  |  pandas  |  matplotlib  |  statsmodels   -   Walmart Sales Forecasting (Kaggle)",
         color="#94a3b8", fontsize=9)
fig.savefig("outputs/linkedin_cover.png", facecolor=fig.get_facecolor())
print("saved outputs/linkedin_cover.png")
