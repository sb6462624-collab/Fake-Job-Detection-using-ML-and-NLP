import pandas as pd
from pathlib import Path

base = Path(r"C:\Users\ASUS\Desktop\FAKE_JOB_DETECTION_PROJECT\dataset\linkedin_124k")

pred = pd.read_csv(base / "linkedin_jobs_predictions.csv", low_memory=False)
original = pd.read_csv(base / "postings.csv", low_memory=False)

pred["fraud_probability"] = pd.to_numeric(
    pred["fraud_probability"], errors="coerce"
)

fake = pred[pred["prediction"] == "FAKE JOB"].copy()

review = pd.concat([
    fake[(fake["fraud_probability"] >= 50) & (fake["fraud_probability"] < 70)].sample(
        n=min(50, len(fake[(fake["fraud_probability"] >= 50) & (fake["fraud_probability"] < 70)])),
        random_state=42
    ),
    fake[(fake["fraud_probability"] >= 70) & (fake["fraud_probability"] < 80)].sample(
        n=min(50, len(fake[(fake["fraud_probability"] >= 70) & (fake["fraud_probability"] < 80)])),
        random_state=42
    ),
    fake[(fake["fraud_probability"] >= 80) & (fake["fraud_probability"] < 90)].sample(
        n=min(50, len(fake[(fake["fraud_probability"] >= 80) & (fake["fraud_probability"] < 90)])),
        random_state=42
    ),
    fake[fake["fraud_probability"] >= 90].sample(
        n=min(50, len(fake[fake["fraud_probability"] >= 90])),
        random_state=42
    )
], ignore_index=True)

extra = original[
    ["job_id", "job_posting_url", "application_url", "formatted_work_type"]
].drop_duplicates("job_id")

review = review.merge(extra, on="job_id", how="left")

review = review.sort_values(
    "fraud_probability",
    ascending=False
)

out = base / "fake_predictions_manual_review.csv"
review.to_csv(out, index=False)

print("MANUAL REVIEW FILE CREATED")
print("Jobs selected:", len(review))
print("Saved to:")
print(out)
print()
print(review[
    ["job_id", "title", "company_profile", "fraud_probability"]
].head(10).to_string(index=False))
