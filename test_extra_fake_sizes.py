import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

from utils.preprocessing import preprocess_job

BASE = Path(r"C:\Users\ASUS\Desktop\FAKE_JOB_DETECTION_PROJECT")

original = pd.read_csv(
    BASE / "dataset" / "fake_job_postings.csv",
    low_memory=False
).fillna("")

extra = pd.read_csv(
    BASE / "dataset" / "fake_10k" / "Fake Postings.csv",
    low_memory=False
).fillna("")

def prepare(df):
    return [
        preprocess_job(
            title=str(r.get("title", "")),
            company_profile=str(r.get("company_profile", "")),
            description=str(r.get("description", "")),
            requirements=str(r.get("requirements", "")),
            benefits=str(r.get("benefits", ""))
        )
        for _, r in df.iterrows()
    ]

print("Preprocessing EMSCAD...")
original["text"] = prepare(original)

print("Preprocessing extra fake jobs...")
extra["text"] = prepare(extra)

original = original[original["text"].str.strip() != ""].copy()
extra = extra[extra["text"].str.strip() != ""].copy()

train, test = train_test_split(
    original,
    test_size=0.20,
    random_state=42,
    stratify=original["fraudulent"]
)

extra = extra[
    ~extra["text"].isin(set(test["text"]))
].drop_duplicates("text").copy()

extra["fraudulent"] = 1

sizes = [0, 500, 1000, 2000, 5000, 10000]

results = []

for size in sizes:

    print("\nTesting extra fake jobs:", size)

    if size == 0:
        training = train[["text", "fraudulent"]].copy()
        name = "Baseline"
    else:
        sample = extra.sample(
            n=min(size, len(extra)),
            random_state=42
        )

        training = pd.concat([
            train[["text", "fraudulent"]],
            sample[["text", "fraudulent"]]
        ], ignore_index=True)

        training = training.drop_duplicates("text")

        name = f"+{size} Fake"

    vectorizer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95
    )

    X_train = vectorizer.fit_transform(training["text"])
    X_test = vectorizer.transform(test["text"])

    model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    )

    model.fit(
        X_train,
        training["fraudulent"].astype(int)
    )

    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)[:, 1]

    y = test["fraudulent"].astype(int)

    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()

    results.append({
        "Training": name,
        "Accuracy": round(accuracy_score(y, pred) * 100, 2),
        "Precision": round(precision_score(y, pred) * 100, 2),
        "Recall": round(recall_score(y, pred) * 100, 2),
        "F1": round(f1_score(y, pred) * 100, 2),
        "ROC_AUC": round(roc_auc_score(y, prob) * 100, 2),
        "False_Positive": fp,
        "False_Negative": fn
    })

results = pd.DataFrame(results)

print("\n==============================================================")
print("EXTRA DATA SIZE COMPARISON")
print("==============================================================")
print(results.to_string(index=False))

out = BASE / "results" / "extra_fake_size_comparison.csv"
results.to_csv(out, index=False)

print("\nSaved:")
print(out)

print("\nCurrent production model has NOT been changed.")
