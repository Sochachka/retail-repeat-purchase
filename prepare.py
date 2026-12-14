"""Verify the UCI workbook and materialize an invoice-level SQLite database."""

import hashlib
import os
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent
URL = "https://archive.ics.uci.edu/static/public/352/online+retail.zip"
DIGEST = "f5385cbb54bbebf7196389109c6b0621faab0c304e3702548165e71c84aede8b"
DATA = ROOT / "data"
DATABASE = DATA / "retail.sqlite"


def archive_path():
    path = DATA / "online-retail.zip"
    if not path.exists():
        response = requests.get(URL, timeout=90)
        response.raise_for_status()
        if hashlib.sha256(response.content).hexdigest() != DIGEST:
            raise ValueError("Unexpected UCI archive. Check the source before updating the checksum.")
        with tempfile.NamedTemporaryFile(dir=DATA, delete=False) as tmp:
            tmp.write(response.content)
        os.replace(tmp.name, path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Local archive differs from the reference snapshot.")
    return path


def clean(rows):
    invoice = rows.InvoiceNo.astype("string").str.strip().str.upper()
    product = rows.StockCode.astype("string").str.strip().str.upper()
    product_ok = product.str.fullmatch(r"[0-9]{5}[A-Z]{0,3}", na=False)
    sale = invoice.str.fullmatch(r"[0-9]+", na=False) & rows.Quantity.gt(0)
    credit = invoice.str.fullmatch(r"C[0-9]+", na=False) & rows.Quantity.lt(0)
    eligible = rows.CustomerID.notna() & rows.InvoiceDate.notna() & product_ok & rows.UnitPrice.gt(0)
    keep = eligible & (sale | credit)
    lines = pd.DataFrame({
        "customer": rows.CustomerID[keep].astype(int),
        "invoice": invoice[keep],
        "day": rows.InvoiceDate[keep].dt.strftime("%Y-%m-%d"),
        "sku": product[keep],
        "pence": (rows.Quantity[keep] * rows.UnitPrice[keep] * 100).round().astype(int),
        "is_sale": sale[keep].astype(int),
    })
    audit = pd.DataFrame([{
        "source_rows": len(rows), "missing_customer": int(rows.CustomerID.isna().sum()),
        "sale_lines": int((keep & sale).sum()), "credit_lines": int((keep & credit).sum()),
        "excluded_lines": int((~keep).sum()), "first_day": lines.day.min(),
        "last_day": lines.day.max(), "sha256": DIGEST,
    }])
    return lines, audit


def prepare():
    DATA.mkdir(exist_ok=True)
    with ZipFile(archive_path()) as archive, archive.open("Online Retail.xlsx") as source:
        rows = pd.read_excel(source, usecols=["InvoiceNo", "StockCode", "Quantity",
                                              "InvoiceDate", "UnitPrice", "CustomerID"])
    lines, audit = clean(rows)
    with tempfile.TemporaryDirectory(dir=DATA) as folder:
        db = Path(folder) / "retail.sqlite"
        with closing(sqlite3.connect(db)) as conn:
            lines.to_sql("lines", conn, index=False, chunksize=10000)
            audit.to_sql("audit", conn, index=False)
            conn.executescript("""
                CREATE TABLE invoices AS
                SELECT customer, invoice, day, is_sale, SUM(pence) AS pence,
                       COUNT(DISTINCT sku) AS products
                FROM lines GROUP BY customer, invoice, day, is_sale;
                CREATE UNIQUE INDEX unique_invoice ON invoices(invoice);
                CREATE INDEX by_day ON invoices(day, customer);
                DROP TABLE lines;
            """)
        os.replace(db, DATABASE)
    print(audit.to_string(index=False))


if __name__ == "__main__":
    prepare()
