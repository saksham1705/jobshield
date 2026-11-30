
import pandas as pd
import numpy as np
import re
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# ==========================================
# 1. LOAD DATASET
# ==========================================

print("\nJOBSHIELD - MACHINE LEARNING ENGINE")
print("=" * 50)

df = pd.read_csv("dataset/fake_job_postings.csv")

print("Dataset loaded:", df.shape)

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
    df[col] = df[col].fillna("")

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

# Remove HTML tags
def clean_text(text):
    text = str(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

df["combined_text"] = df["combined_text"].apply(clean_text)

# ==========================================
# 4. ENCODE TARGET LABELS
# ==========================================

df["fraudulent"] = df["fraudulent"].map({
    "f": 0,
    "t": 1
})

df = df.dropna(subset=["fraudulent"])

X = df["combined_text"]
y = df["fraudulent"].astype(int)

print("\nTarget distribution:")
print(y.value_counts())

# ==========================================
# 5. TRAIN-TEST SPLIT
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
# 6. TF-IDF FEATURE EXTRACTION
# ==========================================

vectorizer = TfidfVectorizer(
    max_features=10000,
    stop_words="english",
    ngram_range=(1, 2),
    sublinear_tf=True
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

print("\nTF-IDF feature extraction completed.")
print("Number of features:", X_train_tfidf.shape[1])

# ==========================================
# 7. INITIALIZE ML MODELS
# ==========================================

models = {
    "Naive Bayes": MultinomialNB(),

    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    ),

    "Linear SVM": LinearSVC(
        class_weight="balanced",
        random_state=42
    )
}

results = []
trained_models = {}

# ==========================================
# 8. TRAIN AND EVALUATE MODELS
# ==========================================

for name, model in models.items():

    print("\nTraining:", name)

    model.fit(X_train_tfidf, y_train)

    predictions = model.predict(X_test_tfidf)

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

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })

    trained_models[name] = model

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        target_names=["Legitimate", "Fraudulent"],
        zero_division=0
    ))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))

# ==========================================
# 9. MODEL COMPARISON
# ==========================================

results_df = pd.DataFrame(results)

print("\n" + "=" * 60)
print("MODEL PERFORMANCE COMPARISON")
print("=" * 60)

print(results_df.to_string(index=False))

os.makedirs("models", exist_ok=True)

results_df.to_csv(
    "models/model_comparison.csv",
    index=False
)

# ==========================================
# 10. SAVE ALL TRAINED MODELS
# ==========================================

for name, model in trained_models.items():

    filename = (
        name.lower().replace(" ", "_") + ".pkl"
    )

    joblib.dump(
        model,
        os.path.join("models", filename)
    )

joblib.dump(
    vectorizer,
    "models/tfidf_vectorizer.pkl"
)

print("\nAll models saved successfully!")

print("\nJOBSHIELD MODEL TRAINING COMPLETED")
print("=" * 50)
