
import pandas as pd
import re
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report

BASE_DIR = Path(__file__).resolve().parent

DATASET_PATH = BASE_DIR / "dataset" / "fake_job_postings.csv"
MODEL_PATH = BASE_DIR / "models" / "experiments" / "tuned_svm_pipeline.pkl"
OUTPUT_PATH = BASE_DIR / "models" / "experiments" / "test_set_predictions.csv"

print("\n" + "=" * 55)
print("JOBSHIELD - TEST SET ERROR ANALYSIS")
print("=" * 55)

# Load dataset and model
df = pd.read_csv(DATASET_PATH)
model = joblib.load(MODEL_PATH)

# Prepare text
text_columns = [
    "title",
    "company_profile",
    "description",
    "requirements",
    "benefits"
]

for col in text_columns:
    df[col] = df[col].fillna("").astype(str)

df["combined_text"] = (
    df["title"] + " " +
    df["company_profile"] + " " +
    df["description"] + " " +
    df["requirements"] + " " +
    df["benefits"]
)

def clean_text(text):
    text = re.sub(r"<[^>]+>", " ", str(text))
    text = re.sub(r"\s+", " ", text)
    return text.strip()

df["combined_text"] = df["combined_text"].apply(clean_text)

# Encode labels
df["fraudulent"] = df["fraudulent"].map({
    "f": 0,
    "t": 1
})

df = df.dropna(subset=["fraudulent"]).copy()
df["fraudulent"] = df["fraudulent"].astype(int)

# Recreate the exact test split
_, X_test, _, y_test = train_test_split(
    df["combined_text"],
    df["fraudulent"],
    test_size=0.20,
    random_state=42,
    stratify=df["fraudulent"]
)

# Predict only on unseen test records
predictions = model.predict(X_test)
decision_scores = model.decision_function(X_test)

# Build results
results = df.loc[X_test.index, [
    "title",
    "company_profile",
    "description",
    "requirements",
    "benefits"
]].copy()

results["actual_label"] = y_test
results["predicted_label"] = predictions
results["decision_score"] = decision_scores

results["actual_label"] = results["actual_label"].map({
    0: "legitimate",
    1: "fraud"
})

results["predicted_label"] = results["predicted_label"].map({
    0: "legitimate",
    1: "fraud"
})

results["error_type"] = "Correct"

results.loc[
    (results["actual_label"] == "fraud") &
    (results["predicted_label"] == "legitimate"),
    "error_type"
] = "False Negative"

results.loc[
    (results["actual_label"] == "legitimate") &
    (results["predicted_label"] == "fraud"),
    "error_type"
] = "False Positive"

# Save results
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
results.to_csv(OUTPUT_PATH, index=False)

# Display evaluation
cm = confusion_matrix(y_test, predictions)

print("\nTEST SET RECORDS:", len(X_test))
print("\nCONFUSION MATRIX:")
print(cm)

print("\nCLASSIFICATION REPORT:")
print(classification_report(
    y_test,
    predictions,
    target_names=["Legitimate", "Fraudulent"],
    zero_division=0
))

print("\nERROR ANALYSIS:")
print(results["error_type"].value_counts())

print("\nFALSE NEGATIVES:")
print(
    results[results["error_type"] == "False Negative"][
        ["title", "decision_score"]
    ].to_string(index=False)
)

print("\nFALSE POSITIVES:")
print(
    results[results["error_type"] == "False Positive"][
        ["title", "decision_score"]
    ].to_string(index=False)
)

print("\nSaved:", OUTPUT_PATH)
print("\nTEST SET ANALYSIS COMPLETED!")
