
import pandas as pd
from pathlib import Path

# ==========================================
# 1. FILE PATHS
# ==========================================

INPUT_PATH = Path(
    "models/experiments/false_negatives.csv"
)

OUTPUT_PATH = Path(
    "models/experiments/false_negatives_for_review.csv"
)


# ==========================================
# 2. CHECK INPUT FILE
# ==========================================

if not INPUT_PATH.exists():
    raise FileNotFoundError(
        f"Input file not found: {INPUT_PATH}\n"
        "Please run analyze_false_negatives.py first."
    )


# ==========================================
# 3. LOAD FALSE NEGATIVE RECORDS
# ==========================================

df = pd.read_csv(INPUT_PATH)

print("====================================")
print("JOBSHIELD - MANUAL REVIEW SYSTEM")
print("====================================")

print("\nTotal records loaded:", len(df))


# ==========================================
# 4. CHECK REQUIRED COLUMNS
# ==========================================

required_columns = [
    "title",
    "description",
    "fraudulent",
    "prediction",
    "decision_score"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns in CSV: {missing_columns}"
    )


# ==========================================
# 5. ADD MANUAL REVIEW COLUMNS
# ==========================================

df["manual_review_label"] = ""

df["reviewer_notes"] = ""

df["review_status"] = "Pending"

df["allowed_labels"] = (
    "fraud / legitimate / uncertain"
)


# ==========================================
# 6. REORDER IMPORTANT COLUMNS
# ==========================================

priority_columns = [
    "title",
    "company_profile",
    "description",
    "requirements",
    "benefits",
    "fraudulent",
    "actual_label",
    "prediction",
    "decision_score",
    "manual_review_label",
    "reviewer_notes",
    "review_status",
    "allowed_labels"
]

existing_priority_columns = [
    col for col in priority_columns
    if col in df.columns
]

remaining_columns = [
    col for col in df.columns
    if col not in existing_priority_columns
]

df = df[
    existing_priority_columns + remaining_columns
]


# ==========================================
# 7. SAVE REVIEW FILE
# ==========================================

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

df.to_csv(
    OUTPUT_PATH,
    index=False
)


# ==========================================
# 8. DISPLAY SUMMARY
# ==========================================

print("\nManual review file created successfully!")

print("\nTotal records:", len(df))

print("\nReview labels:")
print("1. fraud")
print("2. legitimate")
print("3. uncertain")

print("\nOutput saved at:")
print(OUTPUT_PATH)

print("\n====================================")
print("NEXT STEP")
print("====================================")

print(
    "Open false_negatives_for_review.csv "
    "and manually review each posting."
)
