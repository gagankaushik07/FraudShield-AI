
import json
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]

FEATURE_DIR = ROOT / "dataset/processed/features"
OUTPUT_FILE = (
    ROOT / "research/experiments/model_feature_profile.json"
)

SPLITS = ["train", "validation"]

PROFILE_FEATURES = [
    "amount_log1p",
    "sender_prev_out_count",
    "sender_prev_in_count",
    "receiver_prev_in_count",
    "receiver_prev_out_count",
    "sender_prev_out_amount",
    "sender_prev_in_amount",
    "receiver_prev_in_amount",
    "receiver_prev_out_amount",
    "sender_prev_avg_out_amount",
    "sender_prev_avg_in_amount",
    "receiver_prev_avg_in_amount",
    "receiver_prev_avg_out_amount",
    "sender_steps_since_last_activity",
    "receiver_steps_since_last_activity",
]

QUANTILES = [0.50, 0.95, 0.99]


def main():

    print("=" * 65)
    print("FRAUDSHIELD AI")
    print("MODEL FEATURE DISTRIBUTION PROFILE")
    print("=" * 65)

    con = duckdb.connect()
    report = {}

    try:

        for split in SPLITS:

            file_path = FEATURE_DIR / f"{split}_features.parquet"

            if not file_path.exists():
                raise FileNotFoundError(file_path)

            print(f"\n{split.upper()} DATASET")
            print("-" * 65)

            expressions = [
                "COUNT(*) AS total_rows",
                "COUNT_IF(isFraud = 1) AS fraud_rows",
                "COUNT_IF(isFraud = 0) AS legitimate_rows",
            ]

            for feature in PROFILE_FEATURES:

                expressions.append(
                    f'COUNT_IF("{feature}" IS NULL) AS "{feature}__nulls"'
                )

                for label, condition in [
                    ("legitimate", "isFraud = 0"),
                    ("fraud", "isFraud = 1"),
                ]:

                    for q in QUANTILES:

                        expressions.append(
                            f'approx_quantile("{feature}", {q}) '
                            f'FILTER (WHERE {condition}) '
                            f'AS "{feature}__{label}__p{int(q * 100)}"'
                        )

                    expressions.append(
                        f'MAX("{feature}") FILTER '
                        f'(WHERE {condition}) '
                        f'AS "{feature}__{label}__max"'
                    )

            query = (
                "SELECT "
                + ", ".join(expressions)
                + " FROM read_parquet(?)"
            )

            cursor = con.execute(query, [str(file_path)])

            values = cursor.fetchone()
            names = [item[0] for item in cursor.description]

            result = dict(zip(names, values))

            rows = int(result["total_rows"])
            fraud_rows = int(result["fraud_rows"])

            split_report = {
                "total_rows": rows,
                "fraud_rows": fraud_rows,
                "legitimate_rows": int(result["legitimate_rows"]),
                "fraud_rate": fraud_rows / rows,
                "features": {},
            }

            print(f"Rows: {rows:,}")
            print(f"Fraud: {fraud_rows:,}")
            print(f"Fraud rate: {fraud_rows / rows:.6%}")

            for feature in PROFILE_FEATURES:

                null_count = int(
                    result[f"{feature}__nulls"] or 0
                )

                feature_report = {
                    "null_count": null_count,
                    "null_percentage": null_count / rows * 100,
                    "legitimate": {},
                    "fraud": {},
                }

                for label in ["legitimate", "fraud"]:

                    for q in QUANTILES:

                        key = (
                            f"{feature}__{label}__p{int(q * 100)}"
                        )

                        value = result[key]

                        feature_report[label][
                            f"p{int(q * 100)}"
                        ] = (
                            float(value)
                            if value is not None
                            else None
                        )

                    max_value = result[
                        f"{feature}__{label}__max"
                    ]

                    feature_report[label]["max"] = (
                        float(max_value)
                        if max_value is not None
                        else None
                    )

                split_report["features"][feature] = feature_report

                print(
                    f"\n{feature}\n"
                    f"  NULL: {null_count:,} "
                    f"({null_count / rows * 100:.3f}%)"
                )

                for label in ["legitimate", "fraud"]:

                    stats = feature_report[label]

                    print(
                        f"  {label:12} "
                        f"P50={stats['p50']} | "
                        f"P95={stats['p95']} | "
                        f"P99={stats['p99']} | "
                        f"MAX={stats['max']}"
                    )

            report[split] = split_report

    finally:
        con.close()

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(OUTPUT_FILE, "w") as file:
        json.dump(report, file, indent=4)

    print("\n" + "=" * 65)
    print("FEATURE PROFILING COMPLETED")
    print("=" * 65)
    print("Report:", OUTPUT_FILE)


if __name__ == "__main__":
    main()