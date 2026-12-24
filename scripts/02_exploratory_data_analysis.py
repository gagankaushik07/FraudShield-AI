
from pathlib import Path
from collections import Counter, defaultdict
import json

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "dataset" / "raw" / "transactions.csv"
OUTPUT_DIR = ROOT / "research" / "experiments" / "eda"

CHUNK_SIZE = 200_000
SAMPLE_PER_CLASS_PER_CHUNK = 3_000
RANDOM_SEED = 42


def normalize_label(value):
    """Convert a class label into a consistent string."""
    if pd.isna(value):
        return "Missing"

    try:
        number = float(value)
        if number.is_integer():
            return str(int(number))
    except (TypeError, ValueError):
        pass

    return str(value)


# --------------------------------------------------
# 2. PROCESS THE DATASET IN CHUNKS
# --------------------------------------------------

def analyse_dataset():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    fraud_counts = Counter()
    type_counts = Counter()
    type_fraud_counts = Counter()

    step_total_counts = Counter()
    step_fraud_counts = Counter()

    missing_counts = Counter()

    amount_samples = {
        0: [],
        1: []
    }

    total_rows = 0

    print("=" * 60)
    print("FRAUDSHIELD AI - EXPLORATORY DATA ANALYSIS")
    print("=" * 60)

    reader = pd.read_csv(
        DATA_PATH,
        chunksize=CHUNK_SIZE,
        low_memory=False
    )

    for chunk_number, chunk in enumerate(reader, start=1):

        total_rows += len(chunk)

        # Missing values
        missing_counts.update(
            chunk.isna().sum().to_dict()
        )

        # Fraud class distribution
        fraud_counts.update({
            normalize_label(label): int(count)
            for label, count in
            chunk["isFraud"].value_counts(dropna=False).items()
        })

        # Transaction type distribution
        type_counts.update({
            str(label): int(count)
            for label, count in
            chunk["type"].value_counts(dropna=False).items()
        })

        # Fraud counts by transaction type
        fraud_rows = chunk[chunk["isFraud"] == 1]

        type_fraud_counts.update({
            str(label): int(count)
            for label, count in
            fraud_rows["type"].value_counts().items()
        })

        # Transaction volume by simulation step
        step_total_counts.update({
            int(step): int(count)
            for step, count in
            chunk.groupby("step").size().items()
        })

        # Fraud volume by simulation step
        step_fraud_counts.update({
            int(step): int(count)
            for step, count in
            fraud_rows.groupby("step").size().items()
        })

        # Sample amounts for visual analysis.
        # This sample is NOT used to calculate the true fraud rate.
        for label, group in chunk.groupby("isFraud"):

            try:
                class_label = int(label)
            except (TypeError, ValueError):
                continue

            if class_label not in (0, 1):
                continue

            values = group["amount"].dropna()

            sample_size = min(
                SAMPLE_PER_CLASS_PER_CHUNK,
                len(values)
            )

            if sample_size:
                sampled = values.sample(
                    n=sample_size,
                    random_state=RANDOM_SEED + chunk_number
                )

                amount_samples[class_label].extend(
                    sampled.tolist()
                )

        print(
            f"Processed chunk {chunk_number}: "
            f"{total_rows:,} transactions"
        )

    return {
        "total_rows": total_rows,
        "fraud_counts": fraud_counts,
        "type_counts": type_counts,
        "type_fraud_counts": type_fraud_counts,
        "step_total_counts": step_total_counts,
        "step_fraud_counts": step_fraud_counts,
        "missing_counts": missing_counts,
        "amount_samples": amount_samples
    }


# --------------------------------------------------
# 3. FRAUD RATE BY TRANSACTION TYPE
# --------------------------------------------------

def create_type_analysis(data):

    rows = []

    for txn_type, total in data["type_counts"].items():

        fraud = data["type_fraud_counts"].get(txn_type, 0)

        fraud_rate = (
            fraud / total * 100
            if total else 0
        )

        rows.append({
            "transaction_type": txn_type,
            "total_transactions": total,
            "fraud_transactions": fraud,
            "fraud_rate_percent": fraud_rate
        })

    result = pd.DataFrame(rows)

    result = result.sort_values(
        "fraud_rate_percent",
        ascending=False
    )

    result.to_csv(
        OUTPUT_DIR / "fraud_rate_by_type.csv",
        index=False
    )

    return result


# --------------------------------------------------
# 4. DAILY TRANSACTION ANALYSIS
# --------------------------------------------------

def create_daily_analysis(data):

    daily = defaultdict(
        lambda: {
            "transactions": 0,
            "fraud": 0
        }
    )

    for step, total in data["step_total_counts"].items():

        # PaySim uses hourly simulation steps.
        # Group 24 steps into one simulated day.
        day = (step - 1) // 24 + 1

        daily[day]["transactions"] += total

        daily[day]["fraud"] += (
            data["step_fraud_counts"].get(step, 0)
        )

    rows = []

    for day, values in sorted(daily.items()):

        total = values["transactions"]
        fraud = values["fraud"]

        rate = fraud / total * 100 if total else 0

        rows.append({
            "simulation_day": day,
            "transactions": total,
            "fraud_transactions": fraud,
            "fraud_rate_percent": rate
        })

    result = pd.DataFrame(rows)

    result.to_csv(
        OUTPUT_DIR / "daily_fraud_analysis.csv",
        index=False
    )

    return result


# --------------------------------------------------
# 5. GENERATE VISUALIZATIONS
# --------------------------------------------------

def generate_plots(data, type_df, daily_df):

    plt.rcParams.update({
        "figure.figsize": (10, 6),
        "axes.grid": True,
        "grid.alpha": 0.25
    })

    # Plot 1: Fraud distribution

    labels = ["Legitimate (0)", "Fraud (1)"]

    counts = [
        data["fraud_counts"].get("0", 0),
        data["fraud_counts"].get("1", 0)
    ]

    fig, ax = plt.subplots()

    ax.bar(labels, counts)

    ax.set_title("Fraud vs Legitimate Transactions")
    ax.set_ylabel("Number of transactions")

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "01_fraud_distribution.png",
        dpi=150
    )

    plt.close(fig)

    # Plot 2: Transaction type distribution

    types = list(data["type_counts"].keys())
    type_values = list(data["type_counts"].values())

    fig, ax = plt.subplots()

    ax.barh(types, type_values)

    ax.set_title("Transaction Type Distribution")
    ax.set_xlabel("Number of transactions")

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "02_transaction_types.png",
        dpi=150
    )

    plt.close(fig)

    # Plot 3: Fraud rate by transaction type

    fig, ax = plt.subplots()

    ax.bar(
        type_df["transaction_type"],
        type_df["fraud_rate_percent"]
    )

    ax.set_title("Fraud Rate by Transaction Type")
    ax.set_ylabel("Fraud rate (%)")
    ax.tick_params(axis="x", rotation=30)

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "03_fraud_rate_by_type.png",
        dpi=150
    )

    plt.close(fig)

    # Plot 4: Transaction amount distribution.
    # Log1p helps visualize highly skewed amounts.

    fig, ax = plt.subplots()

    for label, name in [
        (0, "Legitimate"),
        (1, "Fraudulent")
    ]:

        values = np.asarray(
            data["amount_samples"][label],
            dtype=float
        )

        values = values[np.isfinite(values) & (values >= 0)]

        if len(values):
            ax.hist(
                np.log1p(values),
                bins=60,
                density=True,
                alpha=0.5,
                label=name
            )

    ax.set_title("Transaction Amount Distribution")
    ax.set_xlabel("log(1 + transaction amount)")
    ax.set_ylabel("Density")
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "04_amount_distribution.png",
        dpi=150
    )

    plt.close(fig)

    # Plot 5: Daily transaction volume

    fig, ax = plt.subplots()

    ax.plot(
        daily_df["simulation_day"],
        daily_df["transactions"],
        marker="o"
    )

    ax.set_title("Daily Transaction Volume")
    ax.set_xlabel("Simulation day")
    ax.set_ylabel("Transactions")

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "05_daily_transactions.png",
        dpi=150
    )

    plt.close(fig)

    # Plot 6: Daily fraud volume

    fig, ax = plt.subplots()

    ax.plot(
        daily_df["simulation_day"],
        daily_df["fraud_transactions"],
        marker="o"
    )

    ax.set_title("Daily Fraudulent Transactions")
    ax.set_xlabel("Simulation day")
    ax.set_ylabel("Fraud transactions")

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "06_daily_fraud.png",
        dpi=150
    )

    plt.close(fig)


# --------------------------------------------------
# 6. SAVE THE RESEARCH SUMMARY
# --------------------------------------------------

def save_summary(data, type_df, daily_df):

    fraud_total = data["fraud_counts"].get("1", 0)
    normal_total = data["fraud_counts"].get("0", 0)

    total = data["total_rows"]

    fraud_percentage = (
        fraud_total / total * 100
        if total else 0
    )

    summary = {
        "total_transactions": total,
        "legitimate_transactions": normal_total,
        "fraudulent_transactions": fraud_total,
        "fraud_percentage": fraud_percentage,
        "transaction_types": dict(data["type_counts"]),
        "missing_values": dict(data["missing_counts"]),
        "fraud_rate_by_type": type_df.to_dict(
            orient="records"
        ),
        "daily_analysis": daily_df.to_dict(
            orient="records"
        ),
        "amount_sample_sizes": {
            str(label): len(values)
            for label, values in data["amount_samples"].items()
        }
    }

    with open(
        OUTPUT_DIR / "eda_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(summary, file, indent=4)

    print("\n" + "=" * 60)
    print("EXPLORATORY DATA ANALYSIS RESULTS")
    print("=" * 60)

    print(f"Total transactions: {total:,}")
    print(f"Legitimate transactions: {normal_total:,}")
    print(f"Fraudulent transactions: {fraud_total:,}")
    print(f"Fraud percentage: {fraud_percentage:.4f}%")

    print("\nFraud rate by transaction type:")
    print(type_df.to_string(index=False))

    print("\nMissing values:")
    print(dict(data["missing_counts"]))

    print("\nOutput directory:")
    print(OUTPUT_DIR)

    print("\nEDA COMPLETED SUCCESSFULLY!")


# --------------------------------------------------
# 7. MAIN EXECUTION
# --------------------------------------------------

if __name__ == "__main__":

    results = analyse_dataset()

    type_analysis = create_type_analysis(results)

    daily_analysis = create_daily_analysis(results)

    generate_plots(
        results,
        type_analysis,
        daily_analysis
    )

    save_summary(
        results,
        type_analysis,
        daily_analysis
    )
