"""Serve booking trends and the historical review replay on localhost."""
import argparse
import base64
import json
import os
import sqlite3
from contextlib import closing
from datetime import date
from io import BytesIO
from pathlib import Path
from threading import Lock

from flask import Flask, abort, render_template, request

from bookings import DB, monthly

os.environ.setdefault("MPLCONFIGDIR", str(Path(".cache/matplotlib").resolve()))
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

METHODS = {"historical": "Historical rate", "logistic": "Logistic regression",
           "boosted": "Boosted trees"}
CHART_LOCK = Lock()


def chart(keys, series, percent=True):
    with CHART_LOCK:
        figure = Figure(figsize=(8, 2.65), layout="constrained")
        axis = figure.subplots()
        for name, values, color in series:
            axis.plot(range(len(keys)), values, color=color, label=name, marker=".", linewidth=2)
        step = max(1, (len(keys) + 6) // 7)
        axis.set_xticks(range(0, len(keys), step), keys[::step], rotation=25, ha="right")
        if percent:
            axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.set_ylim(bottom=0)
        axis.grid(axis="y", alpha=0.2)
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(loc="upper left", fontsize=8, frameon=False)
        output = BytesIO()
        figure.savefig(output, format="png", dpi=120)
    return base64.b64encode(output.getvalue()).decode("ascii")


def date_filter(key):
    raw = request.args.get(key, "")
    if raw:
        try:
            return date.fromisoformat(raw).isoformat()
        except ValueError:
            abort(400, description=f"Invalid {key} date.")
    return ""


def create_app(database=DB):
    app = Flask(__name__)

    @app.get("/")
    def dashboard():
        if not database.is_file():
            abort(503, description="Run bookings.py and train.py to prepare the dashboard.")
        hotel = request.args.get("hotel", "")
        start, end = date_filter("start"), date_filter("end")
        method = request.args.get("method", "historical")
        if method not in METHODS or (end and start > end):
            abort(400, description="Choose a valid method and date range.")

        with closing(sqlite3.connect(database)) as connection:
            connection.execute("BEGIN")
            hotels = [row[0] for row in connection.execute(
                "SELECT DISTINCT hotel FROM bookings ORDER BY hotel"
            )]
            if hotel and hotel not in hotels:
                abort(400, description="Choose a listed hotel.")
            mode = connection.execute("SELECT mode FROM source").fetchone()[0]
            params = (hotel, hotel, start, start, end, end)
            rows = monthly(connection, hotel, start, end)
            channels = connection.execute("""
                SELECT channel, count(*), sum(cancelled)
                FROM bookings
                WHERE (? = '' OR hotel = ?) AND (? = '' OR arrival >= ?)
                  AND (? = '' OR arrival <= ?)
                GROUP BY channel ORDER BY count(*) DESC, channel
            """, params).fetchall()
            trained = connection.execute("""
                SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'evaluation'
            """).fetchone()
            evaluation = None
            risk = []
            if trained:
                evaluation = json.loads(connection.execute("SELECT result FROM evaluation").fetchone()[0])
                risk = connection.execute("""
                    SELECT strftime('%Y-%W', b.arrival), count(*), avg(p.risk),
                           avg(b.cancelled), sum(p.reviewed),
                           sum(p.reviewed * b.cancelled)
                    FROM predictions p JOIN bookings b ON b.id = p.booking_id
                    WHERE p.method = ? AND (? = '' OR b.hotel = ?)
                      AND (? = '' OR b.arrival >= ?) AND (? = '' OR b.arrival <= ?)
                    GROUP BY 1 ORDER BY 1
                """, (method, *params)).fetchall()

        trend = chart([row[0] for row in rows], [
            ("Observed", [row[2] / row[1] for row in rows], "#186b66"),
            ("Rolling 3 months", [row[3] for row in rows], "#a36029"),
        ]) if rows else None
        risk_chart = chart([row[0] for row in risk], [
            ("Average predicted", [row[2] for row in risk], "#186b66"),
            ("Observed", [row[3] for row in risk], "#a36029"),
        ]) if risk else None
        return render_template(
            "dashboard.html", hotels=hotels, hotel=hotel, start=start, end=end,
            bookings=sum(row[1] for row in rows), cancellations=sum(row[2] for row in rows),
            rows=rows, trend=trend, channels=channels, evaluation=evaluation, methods=METHODS,
            method=method, risk=risk, risk_chart=risk_chart, mode=mode,
        )

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DB)
    parser.add_argument("--port", type=int, default=5000)
    args = parser.parse_args()
    create_app(args.db).run(host="127.0.0.1", port=args.port)
