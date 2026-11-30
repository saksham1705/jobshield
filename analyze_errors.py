
import pandas as pd
import re

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import confusion_matrix

print("\nJOBSHIELD - ERROR ANALYSIS")
print("=" * 55)

# Load original dataset
df = pd.read_csv("dataset/fake_job_postings.csv")

# Handle missing text
text_columns = [
    "title",
    "company_profile",
    "description",
    "requirements",
    "benefits"
]

for col in text_columns:
    df[col] = df[col].fillna("")

# Combine text exactly as in training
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

# Encode labels
df["fraudulent"] = df["fraudulent"].map({
    "f": 0,
    "t": 1
})

X = df["combined_text"]
y = df["fraudulent"].astype(int)

# Reproduce original split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Reproduce original TF-IDF
vectorizer = TfidfVectorizer(
    max_features=10000,
    stop_words="english",
    ngram_range=(1, 2),
    sublinear_tf=True
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# Reproduce Linear SVM
model = LinearSVC(
    class_weight="balanced",
    random_state=42
)

model.fit(X_train_tfidf, y_train)

# Predictions
predictions = model.predict(X_test_tfidf)

scores = model.decision_function(X_test_tfidf)

print("\nCONFUSION MATRIX")
print(confusion_matrix(y_test, predictions))

# Build error analysis table
errors = pd.DataFrame({
    "Title": df.loc[X_test.index, "title"].values,
    "Actual": y_test.values,
    "Predicted": predictions,
    "Decision_Score": scores
}, index=X_test.index)

# False positives
fp = errors[
    (errors["Actual"] == 0) &
    (errors["Predicted"] == 1)
]

# False negatives
fn = errors[
    (errors["Actual"] == 1) &
    (errors["Predicted"] == 0)
]

print("\nFALSE POSITIVES:", len(fp))
print("\nFALSE NEGATIVES:", len(fn))

print("\nTOP 10 FALSE POSITIVES")
print(
    fp[["Title", "Decision_Score"]]
    .sort_values("Decision_Score", ascending=False)
    .head(10).to_string(index=False)
)

print("\nTOP 10 FALSE NEGATIVES")
print(
    fn[["Title", "Decision_Score"]]
    .sort_values("Decision_Score")
    .head(10).to_string(index=False)
)

# Save results
errors["Error_Type"] = "Correct"
errors.loc[fp.index, "Error_Type"] = "False Positive"
errors.loc[fn.index, "Error_Type"] = "False Negative"

errors.to_csv(
    "models/misclassified_examples.csv",
    index=False
)

print("\nError analysis saved successfully!")
print("File: models/misclassified_examples.csv")
