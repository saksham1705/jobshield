
import pandas as pd
from sklearn.model_selection import train_test_split

# Load original dataset
df = pd.read_csv("dataset/fake_job_postings.csv")

# Prepare target labels
df["fraudulent"] = df["fraudulent"].map({
    "f": 0,
    "t": 1
})

# Reproduce our original train-test split
X = df.index
y = df["fraudulent"]

train_idx, test_idx = train_test_split(
    X,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Select a legitimate posting from unseen test data
legitimate = df.loc[
    test_idx[test_idx.isin(df.index[df["fraudulent"] == 0])]
].iloc[0]

print("\n========== LEGITIMATE TEST EXAMPLE ==========")

for column in [
    "title",
    "company_profile",
    "description",
    "requirements",
    "benefits"
]:
    value = legitimate[column]

    if pd.isna(value):
        value = ""

    print(f"\n{column.upper()}:\n{value}")

print("\nExpected label: LEGITIMATE (0)")
