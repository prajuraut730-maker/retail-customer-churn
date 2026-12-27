from pathlib import Path
import pandas as pd

sales = pd.read_csv("data/sales_clean.csv", parse_dates=["InvoiceDate"])
cancels = pd.read_csv("data/cancellations.csv", parse_dates=["InvoiceDate"])
labels = pd.read_csv("data/churn_labels.csv")

CUTOFF = pd.Timestamp("2011-09-10")

# Only data before the cutoff, so the model never sees the future
sales = sales[sales["InvoiceDate"] < CUTOFF]
cancels = cancels[cancels["InvoiceDate"] < CUTOFF]

f = sales.groupby("Customer ID").agg(
    first_purchase=("InvoiceDate", "min"),
    last_purchase=("InvoiceDate", "max"),
    frequency=("Invoice", "nunique"),
    monetary=("Revenue", "sum"),
    total_items=("Quantity", "sum"),
    unique_products=("StockCode", "nunique"),
)
f["recency_days"] = (CUTOFF - f["last_purchase"]).dt.days
f["tenure_days"] = (CUTOFF - f["first_purchase"]).dt.days
f["avg_order_value"] = f["monetary"] / f["frequency"]

recent = sales[sales["InvoiceDate"] >= CUTOFF - pd.Timedelta(days=90)]
f["orders_last_90d"] = recent.groupby("Customer ID")["Invoice"].nunique()
f["revenue_last_90d"] = recent.groupby("Customer ID")["Revenue"].sum()
f["cancel_count"] = cancels.groupby("Customer ID")["Invoice"].nunique()
f = f.fillna({"orders_last_90d": 0, "revenue_last_90d": 0, "cancel_count": 0})
f["is_uk"] = (sales.groupby("Customer ID")["Country"].last() == "United Kingdom").astype(int)

f = f.drop(columns=["first_purchase", "last_purchase"]).reset_index()
data = labels.merge(f, on="Customer ID", how="left", validate="one_to_one")

assert len(data) == len(labels)
assert data.isna().sum().sum() == 0

data.to_csv("data/features.csv", index=False)

summary = data.drop(columns="Customer ID").groupby("churn").median().T.round(1)
summary.columns = ["Stayed", "Churned"]
text = summary.to_string()
Path("reports/features.md").write_text(
    f"# Median feature values\n\n```\n{text}\n```\n", encoding="utf-8")
print(f"Customers: {len(data)}, features: {data.shape[1] - 2}\n")
print(text)