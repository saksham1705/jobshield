
import pandas as pd
import numpy as np
import re
import os

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# ==========================================
# 1. LOAD DATASET
# ==========================================

print("\nJOBSHIELD - THRESHOLD OPTIMIZATION")
print("=" * 55)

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
# 4. SAME TRAIN-TEST SPLIT AS ORIGINAL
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
# 5. RECREATE TUNED LINEAR SVM PIPELINE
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
# 6. GENERATE OUT-OF-FOLD SCORES
# ==========================================

print("\nGenerating cross-validation scores...")

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

decision_scores = cross_val_predict(
    pipeline,
    X_train,
    y_train,
    cv=cv,
    method="decision_function",
    n_jobs=-1
)

print("Cross-validation completed!")

# ==========================================
# 7. TEST DIFFERENT THRESHOLDS
# ==========================================

thresholds = np.linspace(
    decision_scores.min(),
    decision_scores.max(),
    301
)

results = []

for threshold in thresholds:

    predictions = (
        decision_scores >= threshold
    ).astype(int)

    results.append({
        "Threshold": threshold,
        "Accuracy": accuracy_score(y_train, predictions),
        "Precision": precision_score(
            y_train, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_train, predictions, zero_division=0
        ),
        "F1 Score": f1_score(
            y_train, predictions, zero_division=0
        )
    })

results_df = pd.DataFrame(results)

# ==========================================
# 8. SHOW BASELINE AND BEST THRESHOLD
# ==========================================

baseline = results_df.iloc[
    (results_df["Threshold"] - 0).abs().argmin()
]

best = results_df.sort_values(
    ["F1 Score", "Recall", "Precision"],
    ascending=False
).iloc[0]

print("\n" + "=" * 55)
print("BASELINE THRESHOLD (0.00)")
print("=" * 55)

print(baseline.to_string())

print("\n" + "=" * 55)
print("BEST THRESHOLD BASED ON F1 SCORE")
print("=" * 55)

print(best.to_string())

# ==========================================
# 9. SHOW TOP 10 THRESHOLDS
# ==========================================

print("\nTOP 10 THRESHOLD RESULTS")
print("=" * 75)

top_results = results_df.sort_values(
    ["F1 Score", "Recall", "Precision"],
    ascending=False
).head(10)

print(top_results.to_string(index=False))

# ==========================================
# 10. SAVE RESULTS
# ==========================================

os.makedirs("models/experiments", exist_ok=True)

results_df.to_csv(
    "models/experiments/threshold_results.csv",
    index=False
)

print("\nResults saved to:")
print("models/experiments/threshold_results.csv")

print("\nRecommended experimental threshold:", round(
    best["Threshold"], 4
))

print("\nIMPORTANT:")
print("No existing model or test-set data was modified.")
print("This threshold is selected using training cross-validation only.")

print("\nTHRESHOLD OPTIMIZATION COMPLETED!")
print("=" * 55)
