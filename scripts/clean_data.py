from pathlib import Path
import pandas as pd

sheets = pd.read_excel("data/online_retail_II.xlsx", sheet_name=None)
df = pd.concat(sheets.values(), ignore_index=True)
log = [("Raw rows", len(df))]

def step(name, data):
    log.append((name, len(data)))
    return data

df = step("After removing duplicates", df.drop_duplicates())
df = step("After removing missing Customer ID", df.dropna(subset=["Customer ID"]))
df["Customer ID"] = df["Customer ID"].astype(int)
df["Invoice"] = df["Invoice"].astype(str)
df["StockCode"] = df["StockCode"].astype(str)

# Product codes start with 5 digits; others are mostly postage, fees and adjustments
df = step("After removing non-product codes", df[df["StockCode"].str.match(r"^\d{5}")])

# Keep cancellations separately: they can be a churn signal
is_cancel = df["Invoice"].str.startswith("C")
cancels = df[is_cancel]
sales = df[~is_cancel]
sales = step("Sales rows (no cancellations)", sales)
sales = step("After removing zero price or quantity",
             sales[(sales["Price"] > 0) & (sales["Quantity"] > 0)]).copy()
sales["Revenue"] = sales["Quantity"] * sales["Price"]

assert sales["Customer ID"].notna().all()
assert (sales["Revenue"] > 0).all()

sales.to_csv("data/sales_clean.csv", index=False)
cancels.to_csv("data/cancellations.csv", index=False)

lines = ["# Cleaning log", ""] + [f"- {n}: {v}" for n, v in log]
lines += [f"- Cancellation rows kept separately: {len(cancels)}",
          f"- Customers in clean sales: {sales['Customer ID'].nunique()}"]
Path("reports/cleaning_log.md").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))