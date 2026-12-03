import pandas as pd
import joblib
from pathlib import Path
from utils.preprocessing import preprocess_job

BASE = Path(r"C:\Users\ASUS\Desktop\FAKE_JOB_DETECTION_PROJECT")

DATA = BASE / "dataset" / "linkedin_124k" / "linkedin_jobs_prepared.csv"
OLD_RESULTS = BASE / "dataset" / "linkedin_124k" / "linkedin_jobs_predictions.csv"

MODEL = BASE / "models" / "improved_1000_logistic_model.pkl"
VECTORIZER = BASE / "models" / "improved_1000_tfidf_vectorizer.pkl"

OUTPUT = BASE / "dataset" / "linkedin_124k" / "linkedin_jobs_improved_predictions.csv"

print("=" * 65)
print("JOBSAFE AI - 123K LINKEDIN IMPROVED MODEL TEST")
print("=" * 65)

model = joblib.load(MODEL)
vectorizer = joblib.load(VECTORIZER)

df = pd.read_csv(DATA, low_memory=False).fillna("")

predictions = []
fraud_probabilities = []
real_probabilities = []
statuses = []

total = len(df)
chunk_size = 5000

print("\nTotal LinkedIn jobs:", f"{total:,}")
print("Testing improved +1000 model...")
print("Please wait. Do not close the terminal.\n")

for start in range(0, total, chunk_size):

    end = min(start + chunk_size, total)
    chunk = df.iloc[start:end]

    valid_texts = []
    valid_positions = []

    chunk_predictions = ["SKIPPED"] * len(chunk)
    chunk_fraud = [""] * len(chunk)
    chunk_real = [""] * len(chunk)
    chunk_status = ["EMPTY AFTER PREPROCESSING"] * len(chunk)

    for position, (_, row) in enumerate(chunk.iterrows()):

        text = preprocess_job(
            title=str(row.get("title", "")),
            company_profile=str(row.get("company_profile", "")),
            description=str(row.get("description", "")),
            requirements=str(row.get("requirements", "")),
            benefits=str(row.get("benefits", ""))
        )

        if str(text).strip():
            valid_texts.append(text)
            valid_positions.append(position)

    if valid_texts:

        X = vectorizer.transform(valid_texts)

        pred = model.predict(X)
        prob = model.predict_proba(X)

        for j, position in enumerate(valid_positions):

            label = "FAKE JOB" if int(pred[j]) == 1 else "REAL JOB"

            chunk_predictions[position] = label
            chunk_fraud[position] = round(float(prob[j][1]) * 100, 2)
            chunk_real[position] = round(float(prob[j][0]) * 100, 2)
            chunk_status[position] = "SUCCESS"

    predictions.extend(chunk_predictions)
    fraud_probabilities.extend(chunk_fraud)
    real_probabilities.extend(chunk_real)
    statuses.extend(chunk_status)

    print(f"Processed {end:,} / {total:,}")

df["improved_prediction"] = predictions
df["improved_fraud_probability"] = fraud_probabilities
df["improved_real_probability"] = real_probabilities
df["improved_status"] = statuses

df.to_csv(OUTPUT, index=False)

real_count = (df["improved_prediction"] == "REAL JOB").sum()
fake_count = (df["improved_prediction"] == "FAKE JOB").sum()
skipped = (df["improved_prediction"] == "SKIPPED").sum()

valid = real_count + fake_count

print("\n" + "=" * 65)
print("IMPROVED MODEL - LINKEDIN RESULTS")
print("=" * 65)

print("Total Rows    :", f"{total:,}")
print("Tested Jobs   :", f"{valid:,}")
print("REAL JOB      :", f"{real_count:,}")
print("FAKE JOB      :", f"{fake_count:,}")
print("Skipped       :", f"{skipped:,}")

if valid:
    print("Real %        :", round(real_count / valid * 100, 2))
    print("Fake %        :", round(fake_count / valid * 100, 2))

if OLD_RESULTS.exists():

    old = pd.read_csv(OLD_RESULTS, low_memory=False)

    old_real = (old["prediction"] == "REAL JOB").sum()
    old_fake = (old["prediction"] == "FAKE JOB").sum()

    print("\n" + "=" * 65)
    print("OLD VS IMPROVED ON 123K LINKEDIN JOBS")
    print("=" * 65)

    print("OLD MODEL")
    print("REAL :", f"{old_real:,}")
    print("FAKE :", f"{old_fake:,}")

    print("\nIMPROVED +1000 MODEL")
    print("REAL :", f"{real_count:,}")
    print("FAKE :", f"{fake_count:,}")

    print("\nChange in FAKE predictions:", f"{fake_count - old_fake:+,}")

print("\nSaved:")
print(OUTPUT)

print("\nIMPORTANT:")
print("Your current JobSafe AI website model was NOT replaced.")
