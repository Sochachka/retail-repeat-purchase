"""Boundary, leakage and reconciliation tests for the CRM study."""

import json
import sqlite3
import unittest

import numpy as np
import pandas as pd

from pipeline import BASE, BUDGETS, FEATURES, K, RESULTS, SQL, TEST, measure, rank, training_rows
from prepare import clean


class SnapshotTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.execute("CREATE TABLE invoices(customer, day, is_sale, pence, products)")
        self.db.executemany("INSERT INTO invoices VALUES (?, ?, ?, ?, ?)", [
            (1, "2011-07-02", 1, 2000, 3),  # 91 days ago
            (1, "2011-07-03", 1, 300, 2),
            (1, "2011-09-30", 0, -100, 1),
            (2, "2011-09-12", 0, -500, 2),
            (3, "2011-09-30", 1, 200, 1),
            (3, "2011-09-30", 1, 600, 4),
            (4, "2011-09-15", 1, 800, 1),
            (4, "2011-10-31", 1, 800, 1),
        ])

    def snapshot(self):
        return pd.read_sql_query(SQL, self.db, params={"cutoff": "2011-10-01"}).set_index("customer")

    def test_history_boundary_and_credits(self):
        df = self.snapshot()
        self.assertEqual(list(df.index), [1, 3, 4])
        self.assertEqual(df.loc[1, ["orders", "recency", "gross", "credit_value"]].tolist(), [1, 90, 3, 1])
        self.assertEqual(df.loc[3, ["orders", "active_days"]].tolist(), [2, 1])

    def test_future_changes_target_only(self):
        before = self.snapshot()
        self.db.executemany("INSERT INTO invoices VALUES (?, ?, ?, ?, ?)", [
            (1, "2011-10-01", 1, 99999, 5), (3, "2011-10-30", 1, 77777, 9),
            (4, "2011-10-10", 0, -300, 1),
        ])
        after = self.snapshot()
        pd.testing.assert_frame_equal(before[FEATURES], after[FEATURES])
        self.assertEqual(after.returned.tolist(), [1, 1, 0])

    def test_training_label_maturity(self):
        samples = pd.DataFrame({"cutoff": ["2011-09-01", "2011-09-02", "2011-10-01"]})
        self.assertEqual(training_rows(samples, TEST[0]).cutoff.tolist(), ["2011-09-01"])

    def test_invalid_transactions_and_missing_id(self):
        rows = pd.DataFrame({
            "CustomerID": [1, 1, 1, None, 2, 2], "InvoiceNo": ["123", "C123", "C234", "456", "678", "890"],
            "StockCode": ["12345A", "12345A", "12345A", "12345A", "POST", "12345"],
            "UnitPrice": [1.50, 1.50, 1.50, 1.50, 1.50, 0.0], "Quantity": [2, -1, 1, 2, 1, 1],
            "InvoiceDate": pd.Timestamp("2011-09-12"),
        })
        lines, audit = clean(rows)
        self.assertEqual(lines.pence.tolist(), [300, -150])
        self.assertEqual(audit.excluded_lines.iloc[0], 4)


class RankingTests(unittest.TestCase):
    def test_priority_and_ties(self):
        rows = pd.DataFrame({"customer": [3, 2, 4, 1], "orders": [2, 2, 3, 2], "recency": [1, 1, 8, 2]})
        self.assertEqual(rank(rows).customer.tolist(), [4, 2, 3, 1])

    def test_metrics_and_budget_guards(self):
        rows = pd.DataFrame({"returned": [1, 1, 0, 1]})
        stats = measure(rows, 2)
        self.assertEqual(stats["precision"], 1)
        self.assertAlmostEqual(stats["recall"], 2 / 3)
        self.assertAlmostEqual(stats["lift"], 4 / 3)
        for invalid in [0, -1, 5]:
            with self.assertRaises(ValueError):
                measure(rows, invalid)


class ReportTests(unittest.TestCase):
    def test_audit_reconciliation(self):
        audit = pd.read_csv(RESULTS / "audit.csv").iloc[0]
        self.assertEqual(audit.sale_lines + audit.credit_lines + audit.excluded_lines, 541909)

    def test_dashboard_matches_curves(self):
        html = (RESULTS / "planner.html").read_text(encoding="utf-8")
        raw = html.split('<script id="data" type="application/json">')[1].split("</script>")[0]
        payload = json.loads(raw)
        table = pd.DataFrame(payload["rows"])
        self.assertNotIn("customer", table)
        pd.testing.assert_frame_equal(table, pd.read_csv(RESULTS / "budget_curve.csv"), atol=1e-7)
        self.assertEqual(len(table), len(TEST) * len(BUDGETS) * 2)
        for _, group in table.groupby(["cutoff", "method"]):
            self.assertEqual(group.budget.tolist(), list(BUDGETS))
            self.assertTrue(group.hits.is_monotonic_increasing)
            self.assertTrue((group.hits <= group.budget).all())
            np.testing.assert_allclose(group.precision, group.hits / group.budget)

    def test_overlap_reconstructs_both_lists(self):
        overlap = pd.read_csv(RESULTS / "overlap.csv")
        scores = pd.read_csv(RESULTS / "holdout.csv")
        for row in scores.itertuples():
            groups = ["both", "rule_only" if row.method == BASE else "model_only"]
            part = overlap[(overlap.cutoff == row.cutoff) & overlap.group.isin(groups)]
            self.assertEqual(part["size"].sum(), K)
            self.assertEqual(part.hits.sum(), row.hits)


if __name__ == "__main__":
    unittest.main()
