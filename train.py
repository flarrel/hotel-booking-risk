"""Replay historical booking reviews and compare ranking methods."""
import argparse
import json
import math
import sqlite3
from collections import Counter
from contextlib import closing
from datetime import date
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from bookings import DB

CUTOFF = "2017-04-01"
REVIEW_SHARE = 0.10
METHODS = ("historical", "logistic", "boosted")


def features(row):
    arrival = date.fromisoformat(row["arrival"])
    return {"hotel": row["hotel"], "lead_days": row["lead"],
            "arrival_month": str(arrival.month), "arrival_weekday": str(arrival.weekday())}


def bucket(row):
    return row["hotel"], sum(row["lead"] >= edge for edge in (7, 30, 90))


def rank_daily(rows, scores):
    """Review a fixed share of each day's bookings after the daily intake closes."""
    groups = {}
    for index, row in enumerate(rows):
        groups.setdefault(row["booked"], []).append(index)
    return {index for group in groups.values()
            for index in sorted(group, key=lambda i: (-scores[i], rows[i]["id"]))
            [:math.ceil(len(group) * REVIEW_SHARE)]}


def calibration(labels, scores):
    bins = np.minimum((scores * 10).astype(int), 9)
    return [{"count": int(mask.sum()), "predicted": float(scores[mask].mean()),
             "observed": float(labels[mask].mean())}
            for n in range(10) if (mask := bins == n).any()]


def evaluate(rows, scores, reviewed, elapsed):
    labels = np.array([row["cancelled"] for row in rows])
    caught = sum(rows[index]["cancelled"] for index in reviewed)
    return {
        "reviewed": len(reviewed), "caught": caught,
        "precision": caught / len(reviewed), "recall": caught / int(labels.sum()),
        "average_precision": average_precision_score(labels, scores),
        "brier": brier_score_loss(labels, scores), "seconds": elapsed,
        "calibration": calibration(labels, scores),
        "by_hotel": {hotel: {"caught": sum(rows[i]["cancelled"] for i in reviewed
                                         if rows[i]["hotel"] == hotel),
                             "total_cancelled": sum(row["cancelled"] for row in rows
                                                    if row["hotel"] == hotel)}
                     for hotel in sorted({row["hotel"] for row in rows})},
    }


def channel_differences(connection):
    query = """
        SELECT hotel, strftime('%Y-%W', arrival) AS week, channel,
               count(*) AS n, sum(cancelled) AS cancelled
        FROM bookings WHERE channel IN ('Direct', 'TA/TO')
        GROUP BY hotel, week, channel
    """
    hotels = {}
    for row in connection.execute(query):
        week = hotels.setdefault(row["hotel"], {}).setdefault(row["week"], [0, 0, 0, 0])
        offset = 0 if row["channel"] == "TA/TO" else 2
        week[offset:offset + 2] = [row["n"], row["cancelled"]]
    rng = np.random.default_rng(42)
    results = {}
    for hotel, weeks in hotels.items():
        values = np.array(list(weeks.values()))
        ta, ta_cancelled, direct, direct_cancelled = values.sum(axis=0)
        if not ta or not direct:
            continue
        blocks = rng.integers(0, len(values), size=(2_000, len(values)))
        totals = values[blocks].sum(axis=1)
        usable = totals[(totals[:, 0] > 0) & (totals[:, 2] > 0)]
        difference = usable[:, 1] / usable[:, 0] - usable[:, 3] / usable[:, 2]
        results[hotel] = {
            "ta_bookings": int(ta), "ta_cancelled": int(ta_cancelled),
            "direct_bookings": int(direct), "direct_cancelled": int(direct_cancelled),
            "difference": ta_cancelled / ta - direct_cancelled / direct,
            "interval": np.quantile(difference, [0.025, 0.975]).tolist(),
        }
    return results


def train(database):
    if not database.is_file():
        raise SystemExit("Load bookings before running the replay.")
    with closing(sqlite3.connect(database)) as connection, connection:
        connection.execute("BEGIN IMMEDIATE")
        connection.row_factory = sqlite3.Row
        training = connection.execute("""
            SELECT * FROM bookings WHERE booked < ? AND finalized < ? ORDER BY id
        """, (CUTOFF, CUTOFF)).fetchall()
        testing = connection.execute(
            "SELECT * FROM bookings WHERE booked >= ? ORDER BY booked, id", (CUTOFF,)
        ).fetchall()
        if len({row["cancelled"] for row in training}) != 2 or len({row["cancelled"] for row in testing}) != 2:
            raise ValueError("Training and test data must both contain the two outcomes.")

        labels = [row["cancelled"] for row in training]
        counts = Counter(bucket(row) for row in training)
        events = Counter(bucket(row) for row in training if row["cancelled"])
        overall = sum(labels) / len(labels)
        models = {
            "logistic": make_pipeline(DictVectorizer(sparse=False), StandardScaler(),
                                      LogisticRegression(max_iter=500)),
            "boosted": make_pipeline(DictVectorizer(sparse=False),
                                     HistGradientBoostingClassifier(max_iter=80, max_leaf_nodes=15,
                                                                    random_state=42)),
        }
        train_x = [features(row) for row in training]
        results = {"cutoff": CUTOFF, "training": len(training), "test": len(testing),
                   "cancelled": sum(row["cancelled"] for row in testing),
                   "review_share": REVIEW_SHARE, "methods": {},
                   "channels": channel_differences(connection)}
        prediction_rows = []
        with threadpool_limits(limits=2):
            for name in METHODS:
                if name in models:
                    models[name].fit(train_x, labels)
                started = perf_counter()
                if name == "historical":
                    groups = [bucket(row) for row in testing]
                    scores = np.array([(events[group] + 20 * overall) / (counts[group] + 20)
                                       for group in groups])
                else:
                    scores = models[name].predict_proba([features(row) for row in testing])[:, 1]
                reviewed = rank_daily(testing, scores)
                elapsed = perf_counter() - started
                results["methods"][name] = evaluate(testing, scores, reviewed, elapsed)
                prediction_rows.extend((row["id"], name, float(scores[i]), int(i in reviewed))
                                       for i, row in enumerate(testing))

        connection.execute("DROP TABLE IF EXISTS evaluation")
        connection.execute("DROP TABLE IF EXISTS predictions")
        connection.execute("""
            CREATE TABLE predictions (
                booking_id INTEGER REFERENCES bookings(id), method TEXT, risk REAL,
                reviewed INTEGER, PRIMARY KEY (method, booking_id)
            )
        """)
        connection.execute("CREATE TABLE evaluation (result TEXT NOT NULL)")
        connection.executemany("INSERT INTO predictions VALUES (?, ?, ?, ?)", prediction_rows)
        connection.execute("INSERT INTO evaluation VALUES (?)", (json.dumps(results),))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DB)
    print(json.dumps(train(parser.parse_args().db), indent=2))


if __name__ == "__main__":
    main()
