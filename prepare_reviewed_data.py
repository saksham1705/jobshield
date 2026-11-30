
import pandas as pd
from pathlib import Path

# Project folders
BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = (
    BASE_DIR / "models" / "experiments"
    / "false_negatives_for_review.csv"
)

OUTPUT_DIR = BASE_DIR / "models" / "experiments"

LABELED_OUTPUT = OUTPUT_DIR / "reviewed_labeled_data.csv"
UNCERTAIN_OUTPUT = OUTPUT_DIR / "uncertain_records.csv"

# Check input file
if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Could not find input file: {INPUT_FILE}"
    )

# Load reviewed CSV
df = pd.read_csv(INPUT_FILE)

# Required columns
required_columns = [
    "manual_review_label",
    "reviewer_notes",
    "review_status"
]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(f"Missing column: {column}")

# Clean review labels
df["manual_review_label"] = (
    df["manual_review_label"]
    .astype("string")
    .str.strip()
    .str.lower()
)

# Keep only completed reviews
reviewed = df[
    df["review_status"].astype("string").str.strip().str.lower()
    == "reviewed"
].copy()

# Separate reliable categories from uncertain ones
labeled_data = reviewed[
    reviewed["manual_review_label"].isin(
        ["fraud", "legitimate"]
    )
].copy()

uncertain_data = reviewed[
    reviewed["manual_review_label"] == "uncertain"
].copy()

# Create a separate target column
labeled_data["training_label"] = (
    labeled_data["manual_review_label"].map({
        "legitimate": 0,
        "fraud": 1
    })
)

# Save new files without changing the original
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

labeled_data.to_csv(LABELED_OUTPUT, index=False)
uncertain_data.to_csv(UNCERTAIN_OUTPUT, index=False)

# Display summary
print("\n===== JOBSHIELD DATA PREPARATION =====")

print(f"Total original records: {len(df)}")
print(f"Completed reviews: {len(reviewed)}")
print(f"Fraud records: {(labeled_data['training_label'] == 1).sum()}")
print(f"Legitimate records: {(labeled_data['training_label'] == 0).sum()}")
print(f"Uncertain records excluded: {len(uncertain_data)}")

print("\nCreated files:")
print(LABELED_OUTPUT)
print(UNCERTAIN_OUTPUT)

print("\nDataset preparation completed successfully!")
