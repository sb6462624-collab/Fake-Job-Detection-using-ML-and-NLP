import pandas as pd
from pathlib import Path
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

from utils.preprocessing import preprocess_job


BASE = Path(r"C:\Users\ASUS\Desktop\FAKE_JOB_DETECTION_PROJECT")

ORIGINAL = BASE / "dataset" / "fake_job_postings.csv"
EXTRA = BASE / "dataset" / "fake_10k" / "Fake Postings.csv"

MODEL_OUT = BASE / "models" / "improved_1000_logistic_model.pkl"
VECTORIZER_OUT = BASE / "models" / "improved_1000_tfidf_vectorizer.pkl"
RESULT_OUT = BASE / "results" / "improved_1000_model_results.csv"
SAMPLE_OUT = BASE / "dataset" / "fake_10k" / "selected_1000_fake_training.csv"


print("=" * 65)
print("JOBSAFE AI - IMPROVED +1000 FAKE JOB MODEL")
print("=" * 65)


# ---------------------------------------------------------
# LOAD DATA
# ---------------------------------------------------------

original = pd.read_csv(
    ORIGINAL,
    low_memory=False
).fillna("")

extra = pd.read_csv(
    EXTRA,
    low_memory=False
).fillna("")

print("\nOriginal EMSCAD :", f"{len(original):,}")
print("Available Extra :", f"{len(extra):,}")


# ---------------------------------------------------------
# PREPROCESS FUNCTION
# ---------------------------------------------------------

def prepare_text(df, name):

    texts = []
    total = len(df)

    print(f"\nPreprocessing {name}...")

    for count, (_, row) in enumerate(df.iterrows(), start=1):

        text = preprocess_job(
            title=str(row.get("title", "")),
            company_profile=str(row.get("company_profile", "")),
            description=str(row.get("description", "")),
            requirements=str(row.get("requirements", "")),
            benefits=str(row.get("benefits", ""))
        )

        texts.append(text)

        if count % 5000 == 0:
            print(f"Processed {count:,} / {total:,}")

    return texts


original["processed_text"] = prepare_text(
    original,
    "EMSCAD"
)

extra["processed_text"] = prepare_text(
    extra,
    "10K Fake Dataset"
)


# ---------------------------------------------------------
# REMOVE EMPTY TEXT
# ---------------------------------------------------------

original = original[
    original["processed_text"].astype(str).str.strip() != ""
].copy()

extra = extra[
    extra["processed_text"].astype(str).str.strip() != ""
].copy()


# ---------------------------------------------------------
# ORIGINAL EMSCAD TRAIN / TEST SPLIT
# ---------------------------------------------------------

train_original, test_original = train_test_split(
    original,
    test_size=0.20,
    random_state=42,
    stratify=original["fraudulent"]
)

print("\nOriginal Training :", f"{len(train_original):,}")
print("Original Test     :", f"{len(test_original):,}")


# ---------------------------------------------------------
# PREVENT TEST DATA LEAKAGE
# ---------------------------------------------------------

test_texts = set(
    test_original["processed_text"]
)

extra = extra[
    ~extra["processed_text"].isin(test_texts)
].copy()

extra = extra.drop_duplicates(
    subset=["processed_text"],
    keep="first"
)

extra["fraudulent"] = 1


# ---------------------------------------------------------
# SELECT EXACTLY 1000 EXTRA FAKE JOBS
# ---------------------------------------------------------

selected_extra = extra.sample(
    n=1000,
    random_state=42
).copy()

selected_extra.to_csv(
    SAMPLE_OUT,
    index=False
)

print("\nSelected Extra Fake Jobs :", f"{len(selected_extra):,}")


# ---------------------------------------------------------
# BUILD AUGMENTED TRAINING DATA
# ---------------------------------------------------------

training = pd.concat(
    [
        train_original[
            ["processed_text", "fraudulent"]
        ],
        selected_extra[
            ["processed_text", "fraudulent"]
        ]
    ],
    ignore_index=True
)

training = training.drop_duplicates(
    subset=["processed_text"],
    keep="first"
)

print("Final Training Rows      :", f"{len(training):,}")

print("\nTraining Label Counts:")
print(
    training["fraudulent"]
    .astype(int)
    .value_counts()
    .sort_index()
)


# ---------------------------------------------------------
# TF-IDF
# ---------------------------------------------------------

print("\nCreating TF-IDF features...")

vectorizer = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95
)

X_train = vectorizer.fit_transform(
    training["processed_text"]
)

X_test = vectorizer.transform(
    test_original["processed_text"]
)

y_train = training["fraudulent"].astype(int)
y_test = test_original["fraudulent"].astype(int)


# ---------------------------------------------------------
# TRAIN LOGISTIC REGRESSION
# ---------------------------------------------------------

print("Training Logistic Regression...")

model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=42
)

model.fit(
    X_train,
    y_train
)


# ---------------------------------------------------------
# TEST MODEL
# ---------------------------------------------------------

prediction = model.predict(X_test)
probability = model.predict_proba(X_test)[:, 1]

accuracy = accuracy_score(
    y_test,
    prediction
)

precision = precision_score(
    y_test,
    prediction,
    zero_division=0
)

recall = recall_score(
    y_test,
    prediction,
    zero_division=0
)

f1 = f1_score(
    y_test,
    prediction,
    zero_division=0
)

roc_auc = roc_auc_score(
    y_test,
    probability
)

tn, fp, fn, tp = confusion_matrix(
    y_test,
    prediction
).ravel()


# ---------------------------------------------------------
# DISPLAY RESULTS
# ---------------------------------------------------------

print("\n" + "=" * 65)
print("IMPROVED MODEL RESULTS")
print("=" * 65)

print("Accuracy        :", f"{accuracy * 100:.2f}%")
print("Precision       :", f"{precision * 100:.2f}%")
print("Fake Job Recall :", f"{recall * 100:.2f}%")
print("F1 Score        :", f"{f1 * 100:.2f}%")
print("ROC-AUC         :", f"{roc_auc * 100:.2f}%")

print("\nConfusion Matrix:")
print([[tn, fp], [fn, tp]])

print("\nFalse Positives :", fp)
print("False Negatives :", fn)


# ---------------------------------------------------------
# SAVE MODEL AND RESULTS
# ---------------------------------------------------------

MODEL_OUT.parent.mkdir(
    parents=True,
    exist_ok=True
)

RESULT_OUT.parent.mkdir(
    parents=True,
    exist_ok=True
)

joblib.dump(
    model,
    MODEL_OUT
)

joblib.dump(
    vectorizer,
    VECTORIZER_OUT
)

results = pd.DataFrame([{
    "model": "Logistic Regression + 1000 Fake Jobs",
    "accuracy": accuracy,
    "precision": precision,
    "recall": recall,
    "f1_score": f1,
    "roc_auc": roc_auc,
    "true_negative": tn,
    "false_positive": fp,
    "false_negative": fn,
    "true_positive": tp
}])

results.to_csv(
    RESULT_OUT,
    index=False
)


print("\n" + "=" * 65)
print("IMPROVED MODEL SAVED SUCCESSFULLY")
print("=" * 65)

print("\nModel:")
print(MODEL_OUT)

print("\nVectorizer:")
print(VECTORIZER_OUT)

print("\nResults:")
print(RESULT_OUT)

print("\nSelected 1000 training jobs:")
print(SAMPLE_OUT)

print("\nIMPORTANT:")
print("Your current JobSafe AI production model was NOT replaced.")
