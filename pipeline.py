"""Reproduce the 30-day repurchase study and the offline campaign planner."""

import json
import sqlite3
from contextlib import closing

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from prepare import DATABASE, ROOT, prepare

FEATURES = ["recency", "oldest_sale", "orders", "active_days", "recent_orders",
            "prior_orders", "gross", "basket_width", "avg_order", "credits", "credit_value"]
SQL = (ROOT / "snapshot.sql").read_text(encoding="utf-8")
RESULTS = ROOT / "results"
K = 300
BUDGETS = range(50, 801, 50)
BASE = "frequency_recency"
VALIDATION = ["2011-07-01", "2011-08-01", "2011-09-01"]
TEST = ["2011-10-01", "2011-11-01"]


def snapshots(conn):
    audit = pd.read_sql_query("SELECT * FROM audit", conn)
    if len(audit) != 1 or audit.loc[0, "source_rows"] != 541909:
        raise ValueError("Unexpected source snapshot")
    if audit.loc[0, "first_day"] > "2010-12-01" or audit.loc[0, "last_day"] < "2011-11-30":
        raise ValueError("History or evaluation horizon is incomplete.")
    frames = []
    for day in pd.date_range("2011-03-01", "2011-11-01", freq="MS"):
        cutoff = day.date().isoformat()
        frame = pd.read_sql_query(SQL, conn, params={"cutoff": cutoff})
        if frame.customer.duplicated().any() or frame.isna().any().any():
            raise ValueError(f"Invalid customer snapshot for {cutoff}")
        frame["cutoff"] = cutoff
        frames.append(frame)
    return pd.concat(frames, ignore_index=True), audit


def training_rows(frame, cutoff):
    matured = pd.to_datetime(frame.cutoff) + pd.Timedelta(days=30)
    return frame.loc[matured <= pd.Timestamp(cutoff)]


def candidates():
    return {
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "boost_7": HistGradientBoostingClassifier(max_leaf_nodes=7, learning_rate=0.06,
                                                 max_iter=100, l2_regularization=3,
                                                 early_stopping=False, random_state=42),
        "boost_15": HistGradientBoostingClassifier(max_leaf_nodes=15, learning_rate=0.06,
                                                  max_iter=100, l2_regularization=3,
                                                  early_stopping=False, random_state=42),
    }


def rank(rows, model=None):
    ranked = rows.copy()
    if model is None:
        return ranked.sort_values(["orders", "recency", "customer"], ascending=[False, True, True])
    ranked["score"] = model.predict_proba(rows[FEATURES])[:, 1]
    return ranked.sort_values(["score", "customer"], ascending=[False, True])


def measure(ranked, budget):
    if not 0 < budget <= len(ranked):
        raise ValueError("Budget outside eligible population")
    positives = int(ranked.returned.sum())
    hits = int(ranked.returned.iloc[:budget].sum())
    base_rate = positives / len(ranked)
    return {"budget": budget, "eligible": len(ranked), "positives": positives,
            "hits": hits, "precision": hits / budget, "recall": hits / positives if positives else 0,
            "lift": hits / budget / base_rate if positives else 0,
            "random_expected": budget * base_rate}


def evaluate_month(rows, models):
    results = []
    for name, model in models.items():
        ordered = rank(rows, model)
        record = {"cutoff": rows.cutoff.iloc[0], "method": name, **measure(ordered, K)}
        if model is not None:
            record["average_precision"] = average_precision_score(ordered.returned, ordered.score)
            record["brier"] = brier_score_loss(ordered.returned, ordered.score)
        results.append(record)
    return results


def validate(frame):
    records = []
    for cutoff in VALIDATION:
        train = training_rows(frame, cutoff)
        models = candidates()
        for model in models.values():
            model.fit(train[FEATURES], train.returned)
        records.extend(evaluate_month(frame.loc[frame.cutoff == cutoff], {BASE: None, **models}))
    report = pd.DataFrame(records)
    means = report[report.method != BASE].groupby("method")[["precision", "average_precision"]].mean()
    winner = means.sort_values(["precision", "average_precision"], ascending=False).index[0]
    return winner, report


def inspect_holdout(frame, name, model):
    metrics, curves, scored, overlap = [], [], [], []
    for cutoff in TEST:
        month = frame[frame.cutoff == cutoff]
        methods = {BASE: None, name: model}
        metrics.extend(evaluate_month(month, methods))
        lists = {}
        for method, estimator in methods.items():
            ordered = rank(month, estimator)
            lists[method] = set(ordered.customer.iloc[:K])
            for budget in BUDGETS:
                curves.append({"cutoff": cutoff, "method": method, **measure(ordered, budget)})
            if estimator is not None:
                scored.append(ordered)
        groups = {"both": lists[name] & lists[BASE], "model_only": lists[name] - lists[BASE],
                  "rule_only": lists[BASE] - lists[name]}
        for group, customers in groups.items():
            subset = month[month.customer.isin(customers)]
            overlap.append({"cutoff": cutoff, "group": group, "size": len(subset),
                            "hits": int(subset.returned.sum())})
    holdout = pd.concat(scored)
    holdout["score_bin"] = pd.cut(holdout.score, np.linspace(0, 1, 11), include_lowest=True)
    calibration = holdout.groupby("score_bin", observed=True).agg(
        rows=("customer", "size"), mean_score=("score", "mean"), observed=("returned", "mean")
    ).reset_index()
    holdout["history"] = pd.cut(holdout.orders, [0, 1, 3, np.inf], labels=["1", "2–3", "4+"])
    segments = holdout.groupby(["cutoff", "history"], observed=True).agg(
        eligible=("customer", "size"), rate=("returned", "mean"), mean_score=("score", "mean")
    ).reset_index()
    return pd.DataFrame(metrics), pd.DataFrame(curves), calibration, segments, pd.DataFrame(overlap)


def overview(curves, selected):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, cutoff, title in zip(axes, TEST, ["Октябрь", "Ноябрь"]):
        period = curves[curves.cutoff == cutoff]
        for method, label, color in [(selected, "Бустинг", "#007969"),
                                     (BASE, "Частота и давность", "#b25e32")]:
            series = period[period.method == method]
            row = series[series.budget == K].iloc[0]
            ax.plot(series.budget, series.precision, color=color, label=label, linewidth=2.3)
            ax.scatter(K, row.precision, color=color, zorder=5)
        ax.axhline(row.positives / row.eligible, color="#67798a", linestyle="--", label="Средняя доля по базе")
        ax.axvline(K, color="#a6b0b1", linewidth=1, zorder=0)
        ax.set(title=title + " 2011", xlabel="Лимит контактов", ylim=(0.2, 1.04), xticks=[50, 150, 300, 450, 600, 800])
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.17)
    axes[0].set_ylabel("Доля повторных покупателей в списке")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.subplots_adjust(bottom=0.25, top=0.89, wspace=0.1)
    fig.savefig(RESULTS / "precision.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


def write_dashboard(curves, selected):
    template = (ROOT / "dashboard.html").read_text(encoding="utf-8")
    payload = {"model": selected, "defaultBudget": K, "rows": curves.to_dict("records")}
    html = template.replace("__REPORT_DATA__", json.dumps(payload, allow_nan=False))
    (RESULTS / "planner.html").write_text(html, encoding="utf-8")


def main():
    if not DATABASE.exists():
        prepare()
    with closing(sqlite3.connect(DATABASE)) as conn:
        frame, audit = snapshots(conn)
    selected, validation = validate(frame)
    train = training_rows(frame, TEST[0])
    model = candidates()[selected].fit(train[FEATURES], train.returned)
    test, curves, calibration, segments, overlap = inspect_holdout(frame, selected, model)
    history = frame.groupby("cutoff").agg(
        customers=("customer", "size"), repeat_buyers=("returned", "sum"),
        repeat_rate=("returned", "mean"), median_orders=("orders", "median"),
        median_recency=("recency", "median"),
    ).reset_index()
    RESULTS.mkdir(exist_ok=True)
    reports = {"audit": audit, "history": history, "validation": validation, "holdout": test,
               "budget_curve": curves, "calibration": calibration, "segments": segments,
               "overlap": overlap}
    for name, table in reports.items():
        table.to_csv(RESULTS / f"{name}.csv", index=False, float_format="%.8f")
    write_dashboard(curves, selected)
    overview(curves, selected)
    print(validation[["cutoff", "method", "hits", "precision"]].to_string(index=False))
    print(test.to_string(index=False))
    print(segments.to_string(index=False))


if __name__ == "__main__":
    main()
