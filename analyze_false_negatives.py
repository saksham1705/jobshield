
import pandas as pd
import joblib
import re
import os

# =====================================
# 1. LOAD DATASET
# =====================================

DATASET_PATH = "dataset/fake_job_postings.csv"

df = pd.read_csv(DATASET_PATH)

print("Dataset loaded successfully!")
print("Total records:", len(df))


# =====================================
# 2. LOAD OPTIMISED SVM PIPELINE
# =====================================

MODEL_PATH = "models/experiments/tuned_svm_pipeline.pkl"

model = joblib.load(MODEL_PATH)

print("\nOptimised SVM pipeline loaded successfully!")


# =====================================
# 3. TEXT CLEANING
# =====================================

def clean_text(text):

    text = str(text)

    # Remove HTML tags
    text = re.sub(r"<[^>]+>", " ", text)

    # Remove extra spaces and newlines
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# =====================================
# 4. CONVERT FRAUD LABELS
# =====================================

# Dataset labels may contain f/t instead of 0/1

y_true = (
    df["fraudulent"]
    .astype(str)
    .str.strip()
    .str.lower()
    .map({
        "f": 0,
        "t": 1,
        "false": 0,
        "true": 1,
        "0": 0,
        "1": 1
    })
)

# Check for unexpected labels

if y_true.isna().any():

    invalid_values = df.loc[
        y_true.isna(), "fraudulent"
    ].unique()

    raise ValueError(
        f"Unexpected values in fraudulent column: {invalid_values}"
    )

y_true = y_true.astype(int)


# =====================================
# 5. COMBINE JOB INFORMATION
# =====================================

text_columns = [
    "title",
    "company_profile",
    "description",
    "requirements",
    "benefits"
]

# Check required columns

missing_columns = [
    col for col in text_columns + ["fraudulent"]
    if col not in df.columns
]

if missing_columns:

    raise ValueError(
        f"Missing dataset columns: {missing_columns}"
    )

# Fill missing values

for column in text_columns:

    df[column] = df[column].fillna("").astype(str)

# Combine all job fields

df["combined_text"] = (
    df["title"] + " " +
    df["company_profile"] + " " +
    df["description"] + " " +
    df["requirements"] + " " +
    df["benefits"]
)

# Clean combined text

df["combined_text"] = (
    df["combined_text"].apply(clean_text)
)


# =====================================
# 6. GENERATE MODEL PREDICTIONS
# =====================================

print("\nGenerating predictions...")

predictions = model.predict(
    df["combined_text"].tolist()
)

decision_scores = model.decision_function(
    df["combined_text"].tolist()
)

df["actual_label"] = y_true
df["prediction"] = predictions
df["decision_score"] = decision_scores


# =====================================
# 7. IDENTIFY FALSE NEGATIVES
# =====================================

# False Negative:
# Actual label = 1 (Fraudulent)
# Predicted label = 0 (Legitimate)

false_negatives = df[
    (df["actual_label"] == 1) &
    (df["prediction"] == 0)
].copy()

# Sort by most negative decision score

false_negatives = false_negatives.sort_values(
    by="decision_score",
    ascending=True
)


# =====================================
# 8. DISPLAY ANALYSIS
# =====================================

print("\n=====================================")
print("       FALSE NEGATIVE ANALYSIS")
print("=====================================")

print(
    "\nTotal fraudulent jobs:",
    int(y_true.sum())
)

print(
    "Missed fraudulent jobs:",
    len(false_negatives)
)

print(
    "Fraud detection recall:",
    round(
        (
            (y_true == 1) & (df["prediction"] == 1)
        ).sum() / max(int(y_true.sum()), 1),
        4
    )
)

print("\n=====================================")
print("   SAMPLE MISSED FRAUDULENT JOBS")
print("=====================================")

if len(false_negatives) == 0:

    print("\nNo false negatives found!")

else:

    for index, row in false_negatives.head(10).iterrows():

        print("\n-------------------------------------")

        print("Record ID:", index)

        print("Job Title:", row["title"])

        print(
            "Company:",
            row["company_profile"][:200]
        )

        print(
            "Decision Score:",
            round(row["decision_score"], 4)
        )

        print("\nJob Description:")

        print(
            row["description"][:500]
        )


# =====================================
# 9. SAVE RESULTS
# =====================================

OUTPUT_PATH = "models/experiments/false_negatives.csv"

os.makedirs(
    "models/experiments",
    exist_ok=True
)

false_negatives.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\n=====================================")
print("ANALYSIS COMPLETED")
print("=====================================")

print("\nTotal missed fraudulent postings:", len(false_negatives))

print("\nResults saved successfully at:")
print(OUTPUT_PATH)
