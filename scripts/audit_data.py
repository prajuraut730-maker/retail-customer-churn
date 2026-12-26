from pathlib import Path
import pandas as pd

# Read both yearly sheets and stack them
sheets = pd.read_excel("data/online_retail_II.xlsx", sheet_name=None)
df = pd.concat(sheets.values(), ignore_index=True)

checks = {
    "Rows": len(df),
    "Exact duplicate rows": df.duplicated().sum(),
    "Missing Customer ID": df["Customer ID"].isna().sum(),
    "Missing Description": df["Description"].isna().sum(),
    "Cancelled invoice lines": df["Invoice"].astype(str).str.startswith("C").sum(),
    "Quantity <= 0": (df["Quantity"] <= 0).sum(),
    "Price <= 0": (df["Price"] <= 0).sum(),
    "Unique customers": df["Customer ID"].nunique(),
    "First date": df["InvoiceDate"].min(),
    "Last date": df["InvoiceDate"].max(),
}

lines = ["# Data audit", ""] + [f"- {name}: {value}" for name, value in checks.items()]
Path("reports/data_audit.md").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))