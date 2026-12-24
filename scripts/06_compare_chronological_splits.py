
from pathlib import Path
from collections import defaultdict
import json

import numpy as np
import pandas as pd


# ==========================================
# PROJECT CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    ROOT / "dataset" / "raw" / "transactions.csv"
)

OUTPUT_PATH = (
    ROOT / "research" / "experiments"
    / "split_strategy_comparison.json"
)

CHUNK_SIZE = 200_000

CURRENT_SPLIT = {
    "train_end": 520,
    "validation_end": 631
}

TRAIN_RATIO = 0.70
VALIDATION_END_RATIO = 0.85


# ==========================================
# 1. CALCULATE TRANSACTIONS PER TIME STEP
# ==========================================

def calculate_step_statistics():

    per_step = defaultdict(
        lambda: {
            "transactions": 0,
            "fraud": 0
        }
    )

    reader = pd.read_csv(
        DATA_PATH,
        usecols=["step", "isFraud"],
        chunksize=CHUNK_SIZE
    )

    for chunk_number, chunk in enumerate(reader, start=1):

        if chunk.isna().any().any():
            raise ValueError("Missing step or fraud values.")

        grouped = chunk.groupby("step")["isFraud"].agg(
            transactions="size",
            fraud="sum"
        )

        for step, row in grouped.iterrows():

            step = int(step)

            per_step[step]["transactions"] += int(
                row["transactions"]
            )

            per_step[step]["fraud"] += int(
                row["fraud"]
            )

        print(f"Processed chunk {chunk_number}")

    return per_step


# ==========================================
# 2. CALCULATE SPLIT STATISTICS
# ==========================================

def calculate_split_report(per_step, boundaries):

    train_end = boundaries["train_end"]
    validation_end = boundaries["validation_end"]

    split_ranges = {
        "train": (
            min(per_step),
            train_end
        ),

        "validation": (
            train_end + 1,
            validation_end
        ),

        "test": (
            validation_end + 1,
            max(per_step)
        )
    }

    total_transactions = sum(
        value["transactions"]
        for value in per_step.values()
    )

    result = {}

    for split_name, (start, end) in split_ranges.items():

        steps = [
            step for step in per_step
            if start <= step <= end
        ]

        transactions = sum(
            per_step[step]["transactions"]
            for step in steps
        )

        fraud = sum(
            per_step[step]["fraud"]
            for step in steps
        )

        legitimate = transactions - fraud

        result[split_name] = {
            "step_start": start,
            "step_end": end,
            "duration_steps": end - start + 1,
            "transactions": transactions,
            "dataset_percentage": (
                transactions / total_transactions * 100
            ),
            "fraud": fraud,
            "legitimate": legitimate,
            "fraud_rate_percent": (
                fraud / transactions * 100
                if transactions else 0
            )
        }

    return result


# ==========================================
# 3. FIND VOLUME-BASED CHRONOLOGICAL BOUNDARIES
# ==========================================

def find_volume_based_boundaries(per_step):

    steps = np.array(
        sorted(per_step.keys()),
        dtype=np.int32
    )

    counts = np.array(
        [
            per_step[int(step)]["transactions"]
            for step in steps
        ],
        dtype=np.int64
    )

    cumulative = np.cumsum(counts)

    total = int(cumulative[-1])

    # Find the nearest complete hourly step to 70%.
    train_candidates = np.arange(
        0,
        len(steps) - 2
    )

    train_idx = train_candidates[
        np.argmin(
            np.abs(
                cumulative[train_candidates]
                - total * TRAIN_RATIO
            )
        )
    ]

    # Find the nearest complete hourly step to 85%.
    validation_candidates = np.arange(
        train_idx + 1,
        len(steps) - 1
    )

    validation_idx = validation_candidates[
        np.argmin(
            np.abs(
                cumulative[validation_candidates]
                - total * VALIDATION_END_RATIO
            )
        )
    ]

    return {
        "train_end": int(steps[train_idx]),
        "validation_end": int(steps[validation_idx])
    }


# ==========================================
# 4. DISPLAY RESULTS
# ==========================================

def display_results(title, results):

    print("\n" + "=" * 75)

    print(title)

    print("=" * 75)

    for split_name, stats in results.items():

        print(f"\n{split_name.upper()}")

        print(
            f"Time steps: "
            f"{stats['step_start']} - {stats['step_end']}"
        )

        print(
            f"Transactions: "
            f"{stats['transactions']:,}"
        )

        print(
            f"Dataset percentage: "
            f"{stats['dataset_percentage']:.2f}%"
        )

        print(
            f"Fraud cases: {stats['fraud']:,}"
        )

        print(
            f"Fraud rate: "
            f"{stats['fraud_rate_percent']:.4f}%"
        )


# ==========================================
# 5. MAIN EXECUTION
# ==========================================

def main():

    if not DATA_PATH.exists():
        raise FileNotFoundError(DATA_PATH)

    print("\nFRAUDSHIELD AI")
    print("CHRONOLOGICAL SPLIT COMPARISON\n")

    per_step = calculate_step_statistics()

    print("\nFinding volume-based boundaries...")

    volume_boundaries = find_volume_based_boundaries(
        per_step
    )

    time_based_results = calculate_split_report(
        per_step,
        CURRENT_SPLIT
    )

    volume_based_results = calculate_split_report(
        per_step,
        volume_boundaries
    )

    print("\nCurrent time-based boundaries:")
    print(CURRENT_SPLIT)

    print("\nVolume-based boundaries:")
    print(volume_boundaries)

    display_results(
        "TIME-BASED CHRONOLOGICAL SPLIT",
        time_based_results
    )

    display_results(
        "TRANSACTION-VOLUME-BASED CHRONOLOGICAL SPLIT",
        volume_based_results
    )

    report = {
        "total_transactions": sum(
            item["transactions"]
            for item in per_step.values()
        ),

        "total_fraud": sum(
            item["fraud"]
            for item in per_step.values()
        ),

        "time_based": {
            "boundaries": CURRENT_SPLIT,
            "results": time_based_results
        },

        "volume_based": {
            "boundaries": volume_boundaries,
            "results": volume_based_results
        }
    }

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        OUTPUT_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(report, file, indent=4)

    print("\nComparison report saved:")
    print(OUTPUT_PATH)

    print("\nSPLIT COMPARISON COMPLETED!")


if __name__ == "__main__":
    main()