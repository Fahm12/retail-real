"""Turn the public Online Retail II workbook into a dense daily demand panel.

Source: UCI Machine Learning Repository, Online Retail II (a UK online
wholesaler, transactions from 2010-12-01 to 2011-12-09). The workbook is not
committed; this script downloads it once and writes two small CSVs.

    python -m src.prepare --top 100

What is dropped, and why:
- returns and cancellations (Quantity <= 0): they are not demand, they are
  reversals, and mixing them makes a series that a forecaster cannot be scored on
- zero or negative prices: free items, adjustments, bad rows
- stock codes that are not products (POST, M, BANK CHARGES, D, C2 and friends)
- SKUs outside the top N by units, which keeps the panel dense enough to score
"""
from __future__ import annotations

import argparse
import io
import subprocess
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
PRODUCT_CODE = r"^\d{5}[A-Za-z]?$"


def download(path: Path) -> Path:
    if not path.exists():
        print("downloading", URL)
        subprocess.run(["curl", "-sL", "-o", str(path), URL], check=True)
    return path


def load_clean(archive: Path, sheet: str = "Year 2010-2011") -> pd.DataFrame:
    with zipfile.ZipFile(archive) as z:
        with z.open("online_retail_II.xlsx") as fh:
            raw = pd.read_excel(io.BytesIO(fh.read()), sheet_name=sheet, engine="openpyxl")
    keep = (raw["Quantity"] > 0) & (raw["Price"] > 0) & \
           raw["StockCode"].astype(str).str.match(PRODUCT_CODE)
    clean = raw[keep].copy()
    clean["date"] = clean["InvoiceDate"].dt.normalize()
    return clean


def build(top: int = 100) -> dict:
    archive = download(DATA / "online_retail_ii.zip")
    clean = load_clean(archive)
    totals = clean.groupby("StockCode")["Quantity"].sum().sort_values(ascending=False)
    chosen = totals.head(top)

    days = pd.date_range(clean["date"].min(), clean["date"].max(), freq="D")
    panel = (clean[clean["StockCode"].isin(chosen.index)]
             .groupby(["StockCode", "date"])["Quantity"].sum())
    dense = (panel.reindex(pd.MultiIndex.from_product([chosen.index, days],
                                                      names=["sku", "date"]), fill_value=0)
             .rename("units")
             .reset_index())
    dense["date"] = dense["date"].dt.strftime("%Y-%m-%d")

    descriptions = (clean.drop_duplicates("StockCode").set_index("StockCode")["Description"]
                    .reindex(chosen.index))
    skus = pd.DataFrame({"sku": chosen.index, "description": descriptions.values,
                         "units": chosen.values})
    DATA.mkdir(exist_ok=True)
    dense.to_csv(DATA / "daily_units.csv", index=False)
    skus.to_csv(DATA / "skus.csv", index=False)
    summary = {
        "transactions": int(len(clean)),
        "skus_in_source": int(clean["StockCode"].nunique()),
        "skus_kept": int(len(chosen)),
        "days": int(len(days)),
        "rows": int(len(dense)),
        "zero_share": round(float((dense["units"] == 0).mean()), 4),
        "units_kept": int(chosen.sum()),
        "first_day": str(days[0].date()),
        "last_day": str(days[-1].date()),
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--top", type=int, default=100)
    args = parser.parse_args()
    summary = build(args.top)
    print(summary)


if __name__ == "__main__":
    main()
