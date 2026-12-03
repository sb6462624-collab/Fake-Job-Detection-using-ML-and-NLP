import pandas as pd
from pathlib import Path
from utils.model_utils import predict_job

src = Path(r"C:\Users\ASUS\Desktop\FAKE_JOB_DETECTION_PROJECT\dataset\linkedin_124k\linkedin_jobs_prepared.csv")
out = Path(r"C:\Users\ASUS\Desktop\FAKE_JOB_DETECTION_PROJECT\dataset\linkedin_124k\linkedin_jobs_predictions.csv")

df = pd.read_csv(src, low_memory=False).fillna("")

predictions = []
fraud_probs = []
real_probs = []
statuses = []

total = len(df)
skipped = 0
errors = 0

print("Starting batch prediction for", f"{total:,}", "jobs...")
print("Empty rows will be skipped automatically.")
print("Please wait. Do not close the terminal.\n")

for i, row in df.iterrows():

    title = str(row.get("title", "")).strip()
    company_profile = str(row.get("company_profile", "")).strip()
    description = str(row.get("description", "")).strip()
    requirements = str(row.get("requirements", "")).strip()
    benefits = str(row.get("benefits", "")).strip()

    combined = " ".join([
        title,
        company_profile,
        description,
        requirements,
        benefits
    ]).strip()

    if not combined:
        predictions.append("SKIPPED")
        fraud_probs.append("")
        real_probs.append("")
        statuses.append("EMPTY JOB INFORMATION")
        skipped += 1
        continue

    try:
        result = predict_job(
            title,
            company_profile,
            description,
            requirements,
            benefits
        )

        predictions.append(result["label"])
        fraud_probs.append(result["fraud_probability"])
        real_probs.append(result["real_probability"])
        statuses.append("SUCCESS")

    except Exception as e:
        predictions.append("ERROR")
        fraud_probs.append("")
        real_probs.append("")
        statuses.append(str(e))
        errors += 1

    if (i + 1) % 5000 == 0:
        print(f"Processed {i + 1:,} / {total:,}")

df["prediction"] = predictions
df["fraud_probability"] = fraud_probs
df["real_probability"] = real_probs
df["batch_status"] = statuses

df.to_csv(out, index=False)

real_count = (df["prediction"] == "REAL JOB").sum()
fake_count = (df["prediction"] == "FAKE JOB").sum()
valid_count = real_count + fake_count

print("\n====================================")
print("BATCH TEST COMPLETED")
print("====================================")

print("Total Rows     :", f"{total:,}")
print("Tested Jobs    :", f"{valid_count:,}")
print("REAL JOB       :", f"{real_count:,}")
print("FAKE JOB       :", f"{fake_count:,}")
print("Skipped Empty  :", f"{skipped:,}")
print("Other Errors   :", f"{errors:,}")

if valid_count > 0:
    print("Real %         :", round(real_count / valid_count * 100, 2))
    print("Fake %         :", round(fake_count / valid_count * 100, 2))

print("\nResults saved to:")
print(out)
