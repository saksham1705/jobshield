
import pandas as pd
import os

# Dataset location
file_path = "dataset/fake_job_postings.csv"

print("=" * 55)
print("          JOBSHIELD - DATASET INSPECTION")
print("=" * 55)

# Check whether the file exists
if not os.path.exists(file_path):
    print("ERROR: Dataset file not found!")
    print("Please check the dataset folder and filename.")
    raise SystemExit

# Load dataset
df = pd.read_csv(file_path, low_memory=False)

# Basic information
print("\n1. DATASET SHAPE")
print("Total records:", df.shape[0])
print("Total columns:", df.shape[1])

print("\n2. COLUMN NAMES")
for column in df.columns:
    print("-", column)

print("\n3. DATA TYPES")
print(df.dtypes)

print("\n4. TARGET DISTRIBUTION")
if "fraudulent" in df.columns:
    print(df["fraudulent"].value_counts(dropna=False))
else:
    print("Target column 'fraudulent' not found.")

print("\n5. MISSING VALUES")
print(df.isnull().sum().sort_values(ascending=False).head(10))

print("\n6. FIRST THREE JOB POSTINGS")
print(df.head(3).to_string())

print("\n" + "=" * 55)
print("          INSPECTION COMPLETED")
print("=" * 55)
