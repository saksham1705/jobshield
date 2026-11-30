
import pandas as pd
import numpy as np
import re
import os

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# ==========================================
# 1. LOAD DATASET
# ==========================================

print("\nJOBSHIELD - TEST SET THRESHOLD EVALUATION")
print("=" * 60)

df = pd.read_csv("dataset/fake_job_postings.csv")

text_columns = [
    "title",
    "company_profile",
    "description",
    "requirements",
    "benefits"
]

for col in text_columns:
    df[col] = df[col].fillna("").astype(str)

# ==========================================
# 2. COMBINE AND CLEAN TEXT
# ==========================================

df["combined_text"] = (
    df["title"] + " " +
    df["company_profile"] + " " +
    df["description"] + " " +
    df["requirements"] + " " +
    df["benefits"]
)

def clean_text(text):
    text = str(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

df["combined_text"] = df["combined_text"].apply(clean_text)

# ==========================================
# 3. ENCODE TARGET
# ==========================================

df["fraudulent"] = df["fraudulent"].map({
    "f": 0,
    "t": 1
})

df = df.dropna(subset=["fraudulent"])

X = df["combined_text"]
y = df["fraudulent"].astype(int)

# ==========================================
# 4. SAME TRAIN-TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# ==========================================
# 5. BUILD TUNED SVM PIPELINE
# ==========================================

pipeline = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            max_features=15000,
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True
        )
    ),
    (
        "svm",
        LinearSVC(
            C=2,
            class_weight="balanced",
            random_state=42
        )
    )
])

# ==========================================
# 6. TRAIN ONLY ON TRAINING DATA
# ==========================================

print("\nTraining tuned Linear SVM...")

pipeline.fit(X_train, y_train)

# ==========================================
# 7. GET TEST SET DECISION SCORES
# ==========================================

print("Generating test-set decision scores...")

scores = pipeline.decision_function(X_test)

# ==========================================
# 8. COMPARE THRESHOLDS
# ==========================================

thresholds = [
    -0.10,
    -0.05,
    0.00,
    0.083712
]

results = []

for threshold in thresholds:

    predictions = (scores >= threshold).astype(int)

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test, predictions, zero_division=0
    )

    recall = recall_score(
        y_test, predictions, zero_division=0
    )

    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    ).ravel()

    results.append({
        "Threshold": threshold,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "True Negatives": tn,
        "False Positives": fp,
        "False Negatives": fn,
        "True Positives": tp
    })

    print("\n" + "=" * 55)
    print("THRESHOLD:", threshold)
    print("=" * 55)

    print("Accuracy :", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall   :", round(recall, 4))
    print("F1 Score :", round(f1, 4))

    print("\nConfusion Matrix:")
    print(confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    ))

# ==========================================
# 9. FINAL COMPARISON TABLE
# ==========================================

results_df = pd.DataFrame(results)

print("\n\nFINAL THRESHOLD COMPARISON")
print("=" * 100)

print(results_df.to_string(index=False))

# ==========================================
# 10. SAVE RESULTS
# ==========================================

os.makedirs("models/experiments", exist_ok=True)

results_df.to_csv(
    "models/experiments/test_threshold_comparison.csv",
    index=False
)

print("\nResults saved to:")
print("models/experiments/test_threshold_comparison.csv")

print("\nIMPORTANT:")
print("The existing saved model was not modified.")
print("The test set was used only for final evaluation.")

print("\nTHRESHOLD EVALUATION COMPLETED!")
print("=" * 60)
