# Hotel Booking Risk

Hotel Booking Risk is a local dashboard for hotel reservations teams. It shows when cancellation rates rise, which booking channels account for cancellations, and how many cancellations each review method finds within a fixed daily review limit.

## Run locally

From the repo folder with Python 3.12:

```sh
python3 -m venv .venv
PIP_CACHE_DIR="$PWD/.cache/pip" .venv/bin/python -m pip install -r requirements.txt
mkdir -p data output
curl --fail --location --max-filesize 25000000 \
  https://raw.githubusercontent.com/rfordatascience/tidytuesday/d75aaa0d31596ad6487ae0db20138067d301e031/data/2020/2020-02-11/hotels.csv \
  --output data/hotels.csv
echo '7c2ae42a7353905ea136e5c2287f17c92c5435826598bfbb8491c6f0c7b1fc06  data/hotels.csv' | shasum -a 256 -c &&
  .venv/bin/python bookings.py &&
  .venv/bin/python train.py > output/evaluation.json
.venv/bin/python app.py
```

Open http://127.0.0.1:5000. Choose a hotel and arrival dates to see booking counts, monthly cancellation trends, and rates by channel. Select a review method to see weekly predicted risk, observed cancellations, and how many bookings it flagged in that date range. The comparison table shows all three methods across the full evaluation period. Running the import again replaces the records and clears old predictions.

To open the dashboard with generated sample data, install the dependencies and run the following commands:

```sh
.venv/bin/python bookings.py --sample --db output/sample.sqlite
.venv/bin/python train.py --db output/sample.sqlite
.venv/bin/python app.py --db output/sample.sqlite
```

## Data and method

The source is [Hotel booking demand datasets](https://doi.org/10.1016/j.dib.2018.11.126), by Nuno António, Ana de Almeida, and Luís Nunes, using the combined [TidyTuesday CSV](https://github.com/rfordatascience/tidytuesday/tree/d75aaa0d31596ad6487ae0db20138067d301e031/data/2020/2020-02-11). It contains 119,390 booking records with scheduled arrivals from July 2015 through August 2017. The outcome uses the publisher's cancellation flag. Import keeps repeated-looking rows because the published file has no booking identifier that would confirm a duplicate.

The replay estimates booking date from scheduled arrival and lead time. Training uses bookings made and finalized before April 1, 2017. The 9,315 held-out bookings were made on or after that date. Model inputs are limited to hotel, lead time, and scheduled arrival calendar features. Archived records can still reflect changes to scheduled dates. The source covers arrivals in a fixed window, so bookings at the window's edges can have a different mix of lead times.

The historical rule uses smoothed cancellation rates by hotel and lead-time band. Logistic regression and boosted trees use the same training records. All three methods review the top 10% of each day's new bookings, rounded up. Model settings were fixed before comparing holdout results. The review list assumes decisions are made after each day's intake closes.

## Results

The holdout contained 2,623 cancellations. Each method flagged 1,011 bookings across the two hotels.

| Method | Cancellations found | Precision | Recall | Average precision | Brier score |
| --- | ---: | ---: | ---: | ---: | ---: |
| Historical rate | 606 | 59.9% | 23.1% | 0.365 | 0.196 |
| Logistic regression | 379 | 37.5% | 14.4% | 0.335 | 0.202 |
| Boosted trees | 408 | 40.4% | 15.6% | 0.379 | 0.190 |

The historical rule found the most cancellations at the review limit. Boosted trees had a lower Brier score and higher average precision across the full holdout. All methods found more cancellations at the city hotel. The historical rule caught 540 of 1,773 there and 66 of 850 at the resort. A hotel-specific review budget would be worth testing before an operational rollout.

In the descriptive analysis, the TA/TO channel had a cancellation rate 26.9 percentage points above direct booking at the city hotel and 14.6 points above direct booking at the resort. The 95% intervals from resampling arrival weeks were 24.2–29.3 and 12.1–17.1 points, respectively. These are historical channel comparisons, and booking mix can account for part of the gap.

The dataset represents two hotels. The replay measures which historical cancellations would have been flagged under a review limit. An operational trial would be needed to measure changes in workload or outcomes.
