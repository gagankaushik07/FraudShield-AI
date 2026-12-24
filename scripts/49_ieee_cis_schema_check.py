from pathlib import Path
import csv
import json

ROOT = Path("dataset/external/ieee_cis/extracted")

def get_header(filename):
    with (ROOT / filename).open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        return next(csv.reader(file))

train_tx = get_header("train_transaction.csv")
test_tx = get_header("test_transaction.csv")
train_id = get_header("train_identity.csv")
test_id = get_header("test_identity.csv")
submission = get_header("sample_submission.csv")

normalized_test_id = [
    name.replace("-", "_") for name in test_id
]

print("=" * 70)
print("IEEE-CIS SCHEMA COMPATIBILITY")
print("=" * 70)

print("\n1. TRANSACTION SCHEMA")
train_features = set(train_tx) - {"isFraud"}
test_features = set(test_tx)

print("Training features:", len(train_features))
print("Test features:", len(test_features))
print("Training-only:", sorted(train_features - test_features))
print("Test-only:", sorted(test_features - train_features))

print("\n2. IDENTITY SCHEMA")
print("Training columns:", len(train_id))
print("Test columns:", len(test_id))
print("Original test columns containing hyphens:")
print([name for name in test_id if "-" in name])

print("\n3. NORMALIZED IDENTITY SCHEMA")
train_set = set(train_id)
normalized_set = set(normalized_test_id)

print("Training-only columns:", sorted(train_set - normalized_set))
print("Test-only after normalization:", sorted(normalized_set - train_set))

collisions = len(normalized_test_id) != len(set(normalized_test_id))
print("Normalization collisions:", collisions)

same_order = train_id == normalized_test_id
print("Column order identical after normalization:", same_order)

print("\n4. JOIN KEY")
print("Training TransactionID present:", "TransactionID" in train_id)
print("Test TransactionID present:", "TransactionID" in test_id)

print("\n5. SUBMISSION SCHEMA")
print("Columns:", submission)

report = {
    "transaction_schema_compatible": train_features == test_features,
    "identity_schema_compatible_after_normalization": train_set == normalized_set,
    "normalization_collisions": collisions,
    "identity_order_identical": same_order,
    "submission_columns": submission,
}

output = Path(
    "research/experiments/ieee_cis_schema_check.json"
)
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(json.dumps(report, indent=2))

print("\nOVERALL RESULT")
print(json.dumps(report, indent=2))
print(f"\nSaved: {output}")

if not report["transaction_schema_compatible"]:
    raise SystemExit("ERROR: Transaction schemas do not match.")

if not report["identity_schema_compatible_after_normalization"]:
    raise SystemExit("ERROR: Identity schemas do not match.")

if collisions:
    raise SystemExit("ERROR: Column normalization created collisions.")

print("\nSCHEMA COMPATIBILITY VERIFIED")
