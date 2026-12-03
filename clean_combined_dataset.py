import pandas as pd
from pathlib import Path

src = Path(r"C:\Users\ASUS\Desktop\FAKE_JOB_DETECTION_PROJECT\dataset\combined_training_candidate.csv")
out = Path(r"C:\Users\ASUS\Desktop\FAKE_JOB_DETECTION_PROJECT\dataset\combined_training_cleaned.csv")

df = pd.read_csv(src, low_memory=False).fillna("")

text_cols = [
    "title",
    "company_profile",
    "description",
    "requirements",
    "benefits"
]

df["_text"] = (
    df[text_cols]
    .astype(str)
    .agg(" ".join, axis=1)
    .str.lower()
    .str.replace(r"\s+", " ", regex=True)
    .str.strip()
)

before = len(df)

cleaned = df.drop_duplicates(
    subset=["_text"],
    keep="first"
).copy()

cleaned = cleaned.drop(columns=["_text"])

cleaned.to_csv(out, index=False)

print("====================================")
print("CLEANED DATASET CREATED")
print("====================================")
print("Before Cleaning :", f"{before:,}")
print("After Cleaning  :", f"{len(cleaned):,}")
print("Removed         :", f"{before - len(cleaned):,}")

print("\nLABEL COUNTS:")
print(cleaned["fraudulent"].value_counts().sort_index())

print("\nSaved to:")
print(out)
