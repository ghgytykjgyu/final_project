"""
train_models.py
----------------
Reads the railway transactions CSV, builds:
  1. A daily aggregate table (revenue, ticket count, delays, cancellations)
     used to train a FORECASTING model (predicts future daily revenue & volume).
  2. A per-transaction feature table used to train a RISK model
     (predicts probability of On Time / Delayed / Cancelled for a planned journey).

Outputs (saved to ./artifacts/):
  - daily_agg.csv             daily aggregated history (for dashboard charts)
  - forecast_revenue.joblib   regressor: date features -> daily revenue
  - forecast_volume.joblib    regressor: date features -> daily ticket count
  - risk_model.joblib         classifier: journey features -> status probabilities
  - encoders.joblib           label encoders / station lists / metadata
"""

import pandas as pd
import numpy as np
import joblib
import os
import sys

from sklearn.ensemble import RandomForestClassifier, GradientBoostingRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, mean_absolute_error

# Path to the CSV: pass as a command-line argument, e.g.
#   python train_models.py "C:\Users\Lenovo\Downloads\cleaned_railway (4).csv"
# Falls back to this default if no argument is given.
DATA_PATH = sys.argv[1] if len(sys.argv) > 1 else "railway.csv"

# artifacts are saved next to this script, in an "artifacts" subfolder
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "artifacts")
os.makedirs(OUT_DIR, exist_ok=True)


def load_data():
    df = pd.read_csv(DATA_PATH)
    df["Date of Journey"] = pd.to_datetime(df["Date of Journey"])
    df["Date of Purchase"] = pd.to_datetime(df["Date of Purchase"])
    df["Railcard"] = df["Railcard"].fillna("None")
    df["Departure Hour"] = pd.to_datetime(df["Departure Time"], format="%H:%M:%S").dt.hour
    return df


# ---------------------------------------------------------------------------
# 1. DAILY AGGREGATION + FORECASTING MODELS
# ---------------------------------------------------------------------------
def build_daily_agg(df):
    daily = df.groupby("Date of Journey").agg(
        revenue=("Price", "sum"),
        tickets=("Transaction ID", "count"),
        delayed=("Journey Status", lambda s: (s == "Delayed").sum()),
        cancelled=("Journey Status", lambda s: (s == "Cancelled").sum()),
    ).reset_index()
    daily = daily.sort_values("Date of Journey").reset_index(drop=True)
    daily["dow"] = daily["Date of Journey"].dt.dayofweek
    daily["day_index"] = (daily["Date of Journey"] - daily["Date of Journey"].min()).dt.days
    daily["month"] = daily["Date of Journey"].dt.month
    daily["delay_rate"] = daily["delayed"] / daily["tickets"]
    daily["cancel_rate"] = daily["cancelled"] / daily["tickets"]
    daily.to_csv(os.path.join(OUT_DIR, "daily_agg.csv"), index=False)
    return daily


def date_features(dates: pd.Series, min_date):
    d = pd.to_datetime(dates)
    return pd.DataFrame({
        "dow": d.dt.dayofweek,
        "day_index": (d - min_date).dt.days,
        "month": d.dt.month,
    })


def train_forecast_models(daily):
    min_date = daily["Date of Journey"].min()
    X = date_features(daily["Date of Journey"], min_date)

    models = {}
    for target, fname in [("revenue", "forecast_revenue.joblib"),
                           ("tickets", "forecast_volume.joblib")]:
        y = daily[target]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, shuffle=False
        )
        model = GradientBoostingRegressor(n_estimators=200, max_depth=3, learning_rate=0.05, random_state=42)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        mae = mean_absolute_error(y_test, preds)
        print(f"[forecast:{target}] MAE on holdout = {mae:.2f}  (mean={y_test.mean():.1f})")
        # refit on full data for best future forecasts
        model.fit(X, y)
        joblib.dump(model, os.path.join(OUT_DIR, fname))
        models[target] = model
    return min_date


# ---------------------------------------------------------------------------
# 2. PER-JOURNEY RISK MODEL (On Time / Delayed / Cancelled)
# ---------------------------------------------------------------------------
RISK_CATEGORICAL = [
    "Purchase Type", "Payment Method", "Railcard", "Ticket Class",
    "Ticket Type", "Departure Station", "Arrival Destination",
]
RISK_NUMERIC = ["Price", "Departure Hour", "dow"]


def train_risk_model(df):
    df = df.copy()
    df["dow"] = df["Date of Journey"].dt.dayofweek

    encoders = {}
    X_parts = []
    for col in RISK_CATEGORICAL:
        le = LabelEncoder()
        X_parts.append(pd.Series(le.fit_transform(df[col].astype(str)), name=col))
        encoders[col] = le

    X = pd.concat(X_parts, axis=1)
    for col in RISK_NUMERIC:
        X[col] = df[col].values

    y = df["Journey Status"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    clf = RandomForestClassifier(
        n_estimators=300, max_depth=14, class_weight="balanced",
        random_state=42, n_jobs=-1
    )
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"[risk model] holdout accuracy = {acc:.3f}")
    print("Feature importances:")
    for col, imp in sorted(zip(X.columns, clf.feature_importances_), key=lambda t: -t[1]):
        print(f"   {col:20s} {imp:.3f}")

    # refit on all data
    clf.fit(X, y)
    joblib.dump(clf, os.path.join(OUT_DIR, "risk_model.joblib"))

    meta = {
        "encoders": encoders,
        "categorical_cols": RISK_CATEGORICAL,
        "numeric_cols": RISK_NUMERIC,
        "classes": list(clf.classes_),
        "stations": sorted(set(df["Departure Station"]) | set(df["Arrival Destination"])),
        "ticket_classes": sorted(df["Ticket Class"].unique().tolist()),
        "ticket_types": sorted(df["Ticket Type"].unique().tolist()),
        "payment_methods": sorted(df["Payment Method"].unique().tolist()),
        "railcards": sorted(df["Railcard"].unique().tolist()),
        "purchase_types": sorted(df["Purchase Type"].unique().tolist()),
        "reason_counts": df["Reason for Delay"].value_counts().to_dict(),
        "route_stats": df.groupby(["Departure Station", "Arrival Destination"]).agg(
            avg_price=("Price", "mean"),
            trips=("Transaction ID", "count"),
            delay_rate=("Journey Status", lambda s: (s == "Delayed").mean()),
            cancel_rate=("Journey Status", lambda s: (s == "Cancelled").mean()),
        ).reset_index().to_dict("records"),
    }
    joblib.dump(meta, os.path.join(OUT_DIR, "encoders.joblib"))
    return meta


def main():
    df = load_data()
    print(f"Loaded {len(df)} rows, {df['Date of Journey'].nunique()} unique journey days")

    # save full per-transaction data (used by the dashboard for filtering & export)
    df.to_csv(os.path.join(OUT_DIR, "full_data.csv"), index=False)

    daily = build_daily_agg(df)
    min_date = train_forecast_models(daily)

    meta = train_risk_model(df)
    meta["min_date"] = min_date
    joblib.dump(meta, os.path.join(OUT_DIR, "encoders.joblib"))

    print("\nAll artifacts saved to:", OUT_DIR)


if __name__ == "__main__":
    main()
