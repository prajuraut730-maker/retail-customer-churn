from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

df = pd.read_csv("data/sales_clean.csv", parse_dates=["InvoiceDate"])

def save_chart(series, title, filename, kind="bar"):
    ax = series.plot(kind=kind, figsize=(10, 5), title=title)
    ax.set_xlabel("")
    plt.tight_layout()
    plt.savefig(f"reports/{filename}")
    plt.close()

monthly = df.groupby(df["InvoiceDate"].dt.to_period("M"))["Revenue"].sum()
save_chart(monthly, "Monthly revenue", "monthly_revenue.png")

countries = df.groupby("Country")["Revenue"].sum().sort_values(ascending=False)
save_chart(countries.head(10), "Top 10 countries by revenue", "top_countries.png")

orders = df.groupby("Customer ID")["Invoice"].nunique()

# Days between one purchase day and the next, per customer
days = df.assign(day=df["InvoiceDate"].dt.normalize())[["Customer ID", "day"]]
days = days.drop_duplicates().sort_values(["Customer ID", "day"])
gaps = days.groupby("Customer ID")["day"].diff().dt.days.dropna()

lines = [
    "# Exploratory analysis", "",
    f"- Repeat buyers: {(orders > 1).mean():.1%}",
    f"- Top country: {countries.index[0]} ({countries.iloc[0] / countries.sum():.1%} of revenue)",
    f"- Median days between purchases: {gaps.median():.0f}",
    f"- Repeat purchases within 90 days: {(gaps <= 90).mean():.1%}",
    "- Note: December 2011 is a partial month (data ends on 9 December)",
]
Path("reports/eda.md").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))