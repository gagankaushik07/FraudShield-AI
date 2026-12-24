
from pathlib import Path
import json
import duckdb

ROOT = Path(__file__).resolve().parents[1]

TRAIN_FILE = (
    ROOT / "dataset/processed/features/train_features.parquet"
)

OUTPUT_DIR = ROOT / "dataset/processed/model_samples"

OUTPUT_FILE = OUTPUT_DIR / "rf_train_sample_1to50.parquet"

REPORT_FILE = (
    ROOT / "research/experiments/random_forest_sampling.json"
)

EXPECTED_FRAUD = 3643
NEGATIVE_HASH_MODULUS = 25


def main():

    print("=" * 65)
    print("FRAUDSHIELD AI")
    print("RANDOM FOREST - TRAINING SAMPLE PREPARATION")
    print("=" * 65)

    if not TRAIN_FILE.exists():
        raise FileNotFoundError(TRAIN_FILE)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect()

    try:

        con.execute("SET memory_limit = '3GB'")
        con.execute("SET threads = 2")

        input_path = str(TRAIN_FILE).replace("'", "''")
        output_path = str(OUTPUT_FILE).replace("'", "''")

        print("\nSampling configuration")
        print("All fraud transactions: retained")
        print("Legitimate transactions: approximately 4%")
        print("Target negative-to-positive ratio: approximately 50:1")

        # Deterministic transaction-level hashing avoids
        # selecting or dropping records based on target-related
        # information other than the required class label.
        con.execute(
            f"""
            COPY (
                SELECT
                    type,
                    amount_log1p,
                    hour_of_day,
                    simulation_day,
                    hour_sin,
                    hour_cos,
                    sender_prev_out_count,
                    sender_prev_in_count,
                    sender_prev_out_amount,
                    sender_prev_in_amount,
                    sender_prev_avg_out_amount,
                    sender_prev_avg_in_amount,
                    sender_has_prior_activity,
                    sender_steps_since_last_activity,
                    receiver_prev_in_count,
                    receiver_prev_out_count,
                    receiver_prev_in_amount,
                    receiver_prev_out_amount,
                    receiver_prev_avg_in_amount,
                    receiver_prev_avg_out_amount,
                    receiver_has_prior_activity,
                    receiver_steps_since_last_activity,
                    isFraud
                FROM read_parquet('{input_path}')
                WHERE
                    isFraud = 1
                    OR (
                        isFraud = 0
                        AND hash(
                            nameOrig || '|'
                            || nameDest || '|'
                            || CAST(step AS VARCHAR) || '|'
                            || CAST(amount AS VARCHAR) || '|'
                            || type
                        ) % {NEGATIVE_HASH_MODULUS} = 0
                    )
            )
            TO '{output_path}'
            (FORMAT PARQUET, COMPRESSION ZSTD)
            """
        )

        result = con.execute(
            """
            SELECT
                COUNT(*) AS total,
                COUNT_IF(isFraud = 1) AS fraud,
                COUNT_IF(isFraud = 0) AS legitimate
            FROM read_parquet(?)
            """,
            [str(OUTPUT_FILE)],
        ).fetchone()

        total, fraud, legitimate = map(int, result)

        if fraud != EXPECTED_FRAUD:
            raise ValueError(
                f"Expected {EXPECTED_FRAUD} fraud records, "
                f"but found {fraud}."
            )

        ratio = legitimate / fraud

        print("\nSAMPLE SUMMARY")
        print("-" * 65)
        print(f"Total rows: {total:,}")
        print(f"Fraud transactions: {fraud:,}")
        print(f"Legitimate transactions: {legitimate:,}")
        print(f"Negative/positive ratio: {ratio:.2f}:1")
        print(f"Fraud prevalence: {fraud / total:.6%}")
        print(f"Output: {OUTPUT_FILE}")

        report = {
            "experiment": "Random Forest Training Sample",
            "sampling_method": "Deterministic hash sampling",
            "legitimate_sampling_modulus": NEGATIVE_HASH_MODULUS,
            "training_rows": total,
            "fraud_count": fraud,
            "legitimate_count": legitimate,
            "negative_positive_ratio": ratio,
            "fraud_prevalence": fraud / total,
            "test_dataset_used": False,
            "output_file": str(OUTPUT_FILE),
        }

        with open(REPORT_FILE, "w") as file:
            json.dump(report, file, indent=4)

        print("\nSampling completed successfully.")
        print("Sampling report:", REPORT_FILE)

    finally:
        con.close()


if __name__ == "__main__":
    main()