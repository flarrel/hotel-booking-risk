"""Load the published booking records and provide dashboard queries."""
import argparse
import calendar
import csv
import random
import sqlite3
from contextlib import closing
from datetime import date, timedelta
from pathlib import Path

DATA = Path("data/hotels.csv")
DB = Path("output/bookings.sqlite")
MONTHS = {month: n for n, month in enumerate(calendar.month_name) if month}


def read_bookings(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        for number, row in enumerate(csv.DictReader(source), 2):
            try:
                arrival = date(int(row["arrival_date_year"]),
                               MONTHS[row["arrival_date_month"]],
                               int(row["arrival_date_day_of_month"]))
                lead = int(row["lead_time"])
                booked = arrival - timedelta(days=lead)
                finalized = date.fromisoformat(row["reservation_status_date"])
                cancelled = int(row["is_canceled"])
                if lead < 0 or cancelled not in (0, 1) or not row["hotel"].strip():
                    raise ValueError("invalid lead time, outcome or hotel")
                yield (row["hotel"], booked.isoformat(), arrival.isoformat(),
                       finalized.isoformat(), lead,
                       row["distribution_channel"].strip() or "Unknown", cancelled)
            except (ValueError, KeyError, OverflowError) as exc:
                raise ValueError(f"Invalid booking on CSV line {number}: {exc}") from exc


def sample_bookings():
    rng = random.Random(42)
    start = date(2016, 7, 1)
    for _ in range(1_200):
        booked = start + timedelta(days=rng.randrange(380))
        lead = rng.randrange(1, 45)
        arrival = booked + timedelta(days=lead)
        cancelled = int(rng.random() < 0.15 + lead / 100)
        finalized = arrival if cancelled else arrival + timedelta(days=2)
        yield (rng.choice(("City Hotel", "Resort Hotel")), booked.isoformat(),
               arrival.isoformat(), finalized.isoformat(), lead,
               rng.choice(("Direct", "TA/TO")), cancelled)


def load(path, database, sample=False):
    database.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(database)) as connection, connection:
        connection.executescript("""
            BEGIN;
            DROP TABLE IF EXISTS evaluation;
            DROP TABLE IF EXISTS predictions;
            DROP TABLE IF EXISTS bookings;
            DROP TABLE IF EXISTS source;
            CREATE TABLE bookings (
                id INTEGER PRIMARY KEY, hotel TEXT NOT NULL,
                booked TEXT NOT NULL, arrival TEXT NOT NULL, finalized TEXT NOT NULL,
                lead INTEGER NOT NULL CHECK (lead >= 0), channel TEXT NOT NULL,
                cancelled INTEGER NOT NULL CHECK (cancelled IN (0, 1))
            );
            CREATE INDEX bookings_arrival ON bookings(hotel, arrival);
            CREATE TABLE source (mode TEXT NOT NULL);
        """)
        connection.execute("INSERT INTO source VALUES (?)",
                           ("sample" if sample else "published",))
        connection.executemany(
            "INSERT INTO bookings VALUES (NULL, ?, ?, ?, ?, ?, ?, ?)",
            sample_bookings() if sample else read_bookings(path),
        )
        count = connection.execute("SELECT count(*) FROM bookings").fetchone()[0]
        if not count:
            raise ValueError("No bookings found")
    return count


def monthly(connection, hotel="", start="", end=""):
    return connection.execute("""
        WITH months AS (
            SELECT substr(arrival, 1, 7) AS month,
                   count(*) AS bookings, sum(cancelled) AS cancellations
            FROM bookings
            WHERE (? = '' OR hotel = ?)
              AND (? = '' OR arrival >= ?) AND (? = '' OR arrival <= ?)
            GROUP BY month
        )
        SELECT month, bookings, cancellations,
               1.0 * sum(cancellations) OVER recent / sum(bookings) OVER recent AS rolling
        FROM months
        WINDOW recent AS (ORDER BY month ROWS BETWEEN 2 PRECEDING AND CURRENT ROW)
        ORDER BY month
    """, (hotel, hotel, start, start, end, end)).fetchall()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--csv", type=Path, default=DATA)
    parser.add_argument("--db", type=Path, default=DB)
    args = parser.parse_args()
    print(f"Loaded {load(args.csv, args.db, args.sample):,} bookings")


if __name__ == "__main__":
    main()
