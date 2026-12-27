from pathlib import Path
import pandas as pd

df = pd.read_csv("data/sales_clean.csv", parse_dates=["InvoiceDate"])

CUTOFF = pd.Timestamp("2011-09-10")
END = CUTOFF + pd.Timedelta(days=90)
ACTIVE_FROM = CUTOFF - pd.Timedelta(days=365)

history = df[(df["InvoiceDate"] >= ACTIVE_FROM) & (df["InvoiceDate"] < CUTOFF)]
future = df[(df["InvoiceDate"] >= CUTOFF) & (df["InvoiceDate"] < END)]

labels = pd.DataFrame({"Customer ID": history["Customer ID"].unique()})
labels["churn"] = (~labels["Customer ID"].isin(future["Customer ID"])).astype(int)

assert labels["Customer ID"].is_unique
assert history["InvoiceDate"].max() < CUTOFF

labels.to_csv("data/churn_labels.csv", index=False)

lines = [
    "# Churn labels", "",
    f"- Cutoff date: {CUTOFF.date()}",
    "- Eligible: bought in the 365 days before the cutoff",
    "- Churn: no purchase in the 90 days from the cutoff",
    f"- Customers: {len(labels)}",
    f"- Churned: {labels['churn'].sum()}",
    f"- Churn rate: {labels['churn'].mean():.1%}",
]
Path("reports/churn_labels.md").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))