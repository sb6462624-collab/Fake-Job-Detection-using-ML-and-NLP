import pandas as pd
from pathlib import Path

base = Path(r"C:\Users\ASUS\Desktop\FAKE_JOB_DETECTION_PROJECT\dataset")

original_path = base / "fake_job_postings.csv"
new_path = base / "fake_10k" / "Fake Postings.csv"
output_path = base / "combined_training_candidate.csv"

original = pd.read_csv(original_path, low_memory=False)
new = pd.read_csv(new_path, low_memory=False)

# Keep the original EMSCAD structure
for column in original.columns:
    if column not in new.columns:
        new[column] = ""

new = new[original.columns]

combined = pd.concat(
    [original, new],
    ignore_index=True
)

combined.to_csv(output_path, index=False)

print("====================================")
print("COMBINED DATASET CREATED")
print("====================================")
print("Original EMSCAD :", f"{len(original):,}")
print("New Fake Jobs   :", f"{len(new):,}")
print("Total Rows      :", f"{len(combined):,}")
print()
print("LABEL COUNTS:")
print(combined["fraudulent"].value_counts().sort_index())
print()
print("Saved to:")
print(output_path)
