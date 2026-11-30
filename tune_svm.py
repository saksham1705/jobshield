
import pandas as pd
import numpy as np
import re
import os
import joblib

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    StratifiedKFold
)

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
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

print("\n" + "=" * 60)
print("JOBSHIELD - LINEAR SVM OPTIMISATION")
print("=" * 60)

df = pd.read_csv("dataset/fake_job_postings.csv")

print("\nDataset loaded:", df.shape)

# ==========================================
# 2. HANDLE MISSING VALUES
# ==========================================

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
# 3. COMBINE TEXT FEATURES
# ==========================================

df["combined_text"] = (
    df["title"] + " " +
    df["company_profile"] + " " +
    df["description"] + " " +
    df["requirements"] + " " +
    df["benefits"]
)

# ==========================================
# 4. CLEAN TEXT
# ==========================================

def clean_text(text):
    text = str(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

df["combined_text"] = df["combined_text"].apply(clean_text)

# ==========================================
# 5. ENCODE TARGET LABELS
# ==========================================

df["fraudulent"] = df["fraudulent"].map({
    "f": 0,
    "t": 1
})

df = df.dropna(subset=["fraudulent"])

X = df["combined_text"]
y = df["fraudulent"].astype(int)

print("\nTARGET DISTRIBUTION:")
print(y.value_counts())

# ==========================================
# 6. TRAIN-TEST SPLIT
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
# 7. CREATE TF-IDF + SVM PIPELINE
# ==========================================

pipeline = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            max_features=10000,
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True
        )
    ),
    (
        "svm",
        LinearSVC(
            class_weight="balanced",
            random_state=42
        )
    )
])

# ==========================================
# 8. DEFINE HYPERPARAMETER GRID
# ==========================================

param_grid = {
    "tfidf__max_features": [10000, 15000],
    "tfidf__ngram_range": [(1, 1), (1, 2)],
    "svm__C": [0.5, 1, 2]
}

# ==========================================
# 9. STRATIFIED CROSS VALIDATION
# ==========================================

cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)

grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    scoring="f1",
    cv=cv,
    n_jobs=-1,
    verbose=1,
    refit=True
)

print("\nStarting Grid Search...")
print("Parameter combinations: 12")
print("Cross-validation folds: 3")
print("Total model fits: 36")

grid_search.fit(X_train, y_train)

# ==========================================
# 10. DISPLAY BEST PARAMETERS
# ==========================================

print("\n" + "=" * 60)
print("BEST PARAMETERS")
print("=" * 60)

print(grid_search.best_params_)

print("\nBest Cross-Validation F1 Score:")
print(round(grid_search.best_score_, 4))

# ==========================================
# 11. LOAD ORIGINAL BASELINE MODEL
# ==========================================

baseline_model = joblib.load(
    "models/linear_svm.pkl"
)

baseline_vectorizer = joblib.load(
    "models/tfidf_vectorizer.pkl"
)

X_test_baseline = baseline_vectorizer.transform(X_test)

baseline_predictions = baseline_model.predict(
    X_test_baseline
)

# ==========================================
# 12. EVALUATE OPTIMISED MODEL
# ==========================================

best_model = grid_search.best_estimator_

tuned_predictions = best_model.predict(X_test)

# ==========================================
# 13. MODEL EVALUATION FUNCTION
# ==========================================

def evaluate_model(name, actual, predicted):

    return {
        "Model": name,

        "Accuracy": accuracy_score(
            actual, predicted
        ),

        "Precision": precision_score(
            actual, predicted,
            zero_division=0
        ),

        "Recall": recall_score(
            actual, predicted,
            zero_division=0
        ),

        "F1 Score": f1_score(
            actual, predicted,
            zero_division=0
        )
    }

# ==========================================
# 14. COMPARE BOTH MODELS
# ==========================================

comparison = pd.DataFrame([
    evaluate_model(
        "Original Linear SVM",
        y_test,
        baseline_predictions
    ),

    evaluate_model(
        "Optimised Linear SVM",
        y_test,
        tuned_predictions
    )
])

print("\n" + "=" * 60)
print("FINAL MODEL PERFORMANCE COMPARISON")
print("=" * 60)

print(comparison.round(4).to_string(index=False))

# ==========================================
# 15. CONFUSION MATRIX
# ==========================================

print("\nOPTIMISED MODEL CONFUSION MATRIX:")

cm = confusion_matrix(
    y_test,
    tuned_predictions
)

print(cm)

print("\nCONFUSION MATRIX INTERPRETATION:")
print("True Negatives:", cm[0][0])
print("False Positives:", cm[0][1])
print("False Negatives:", cm[1][0])
print("True Positives:", cm[1][1])

# ==========================================
# 16. CLASSIFICATION REPORT
# ==========================================

print("\nOPTIMISED MODEL CLASSIFICATION REPORT:")

print(
    classification_report(
        y_test,
        tuned_predictions,
        target_names=[
            "Legitimate",
            "Fraudulent"
        ],
        zero_division=0
    )
)

# ==========================================
# 17. SAVE EXPERIMENT RESULTS
# ==========================================

os.makedirs(
    "models/experiments",
    exist_ok=True
)

comparison.to_csv(
    "models/experiments/svm_comparison.csv",
    index=False
)

cv_results = pd.DataFrame(
    grid_search.cv_results_
)

cv_results.to_csv(
    "models/experiments/grid_search_results.csv",
    index=False
)

# ==========================================
# 18. SAVE OPTIMISED PIPELINE
# ==========================================

joblib.dump(
    best_model,
    "models/experiments/tuned_svm_pipeline.pkl"
)

# ==========================================
# 19. COMPLETION
# ==========================================

print("\n" + "=" * 60)
print("JOBSHIELD SVM OPTIMISATION COMPLETED")
print("=" * 60)

print("\nFILES SAVED SUCCESSFULLY:")

print("1. models/experiments/svm_comparison.csv")

print("2. models/experiments/grid_search_results.csv")

print("3. models/experiments/tuned_svm_pipeline.pkl")

print("\nOriginal models remain unchanged.")
print("\nExperiment completed successfully!")
