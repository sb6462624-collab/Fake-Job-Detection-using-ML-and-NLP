import pandas as pd
import numpy as np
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

ORIGINAL_DATA = BASE / "dataset" / "fake_job_postings.csv"
EXTRA_FAKE_DATA = BASE / "dataset" / "fake_10k" / "Fake Postings.csv"

MODEL_OUT = BASE / "models" / "experimental_augmented_logistic_model.pkl"
VECTORIZER_OUT = BASE / "models" / "experimental_augmented_tfidf_vectorizer.pkl"
RESULT_OUT = BASE / "results" / "augmented_model_comparison.csv"


print("=" * 65)
print("JOBSAFE AI - EXPERIMENTAL AUGMENTED MODEL")
print("=" * 65)

# ---------------------------------------------------------
# 1. LOAD DATA
# ---------------------------------------------------------

original = pd.read_csv(ORIGINAL_DATA, low_memory=False).fillna("")
extra = pd.read_csv(EXTRA_FAKE_DATA, low_memory=False).fillna("")

print("\nOriginal EMSCAD rows :", f"{len(original):,}")
print("Extra fake rows      :", f"{len(extra):,}")


# ---------------------------------------------------------
# 2. PREPROCESS
# ---------------------------------------------------------

def prepare_text(df):
    texts = []

    total = len(df)

    for i, row in df.iterrows():
        text = preprocess_job(
            title=str(row.get("title", "")),
            company_profile=str(row.get("company_profile", "")),
            description=str(row.get("description", "")),
            requirements=str(row.get("requirements", "")),
            benefits=str(row.get("benefits", ""))
        )

        texts.append(text)

        if (i + 1) % 5000 == 0:
            print(f"Preprocessed {i + 1:,} / {total:,}")

    return texts


print("\nPreprocessing original EMSCAD...")
original["processed_text"] = prepare_text(original)

print("\nPreprocessing extra fake dataset...")
extra["processed_text"] = prepare_text(extra)


# Remove unusable text
original = original[
    original["processed_text"].astype(str).str.strip() != ""
].copy()

extra = extra[
    extra["processed_text"].astype(str).str.strip() != ""
].copy()


# ---------------------------------------------------------
# 3. SPLIT ORIGINAL EMSCAD ONLY
# ---------------------------------------------------------

train_original, test_original = train_test_split(
    original,
    test_size=0.20,
    random_state=42,
    stratify=original["fraudulent"]
)

print("\nOriginal training rows :", f"{len(train_original):,}")
print("Original test rows     :", f"{len(test_original):,}")


# ---------------------------------------------------------
# 4. PREVENT DATA LEAKAGE
# ---------------------------------------------------------

test_texts = set(test_original["processed_text"])

extra = extra[
    ~extra["processed_text"].isin(test_texts)
].copy()

extra = extra.drop_duplicates(
    subset=["processed_text"],
    keep="first"
)

extra["fraudulent"] = 1

print("Unique external fake training rows:", f"{len(extra):,}")


# ---------------------------------------------------------
# 5. BASELINE MODEL
# ---------------------------------------------------------

print("\n" + "=" * 65)
print("TRAINING BASELINE MODEL")
print("=" * 65)

baseline_vectorizer = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95
)

X_train_base = baseline_vectorizer.fit_transform(
    train_original["processed_text"]
)

X_test_base = baseline_vectorizer.transform(
    test_original["processed_text"]
)

y_train_base = train_original["fraudulent"].astype(int)
y_test = test_original["fraudulent"].astype(int)

baseline_model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=42
)

baseline_model.fit(X_train_base, y_train_base)

baseline_pred = baseline_model.predict(X_test_base)
baseline_prob = baseline_model.predict_proba(X_test_base)[:, 1]


# ---------------------------------------------------------
# 6. AUGMENTED MODEL
# ---------------------------------------------------------

print("\n" + "=" * 65)
print("TRAINING AUGMENTED MODEL")
print("=" * 65)

augmented_train = pd.concat(
    [
        train_original[
            ["processed_text", "fraudulent"]
        ],
        extra[
            ["processed_text", "fraudulent"]
        ]
    ],
    ignore_index=True
)

augmented_train = augmented_train.drop_duplicates(
    subset=["processed_text"],
    keep="first"
)

print("Augmented training rows:", f"{len(augmented_train):,}")

print("\nAugmented label counts:")
print(
    augmented_train["fraudulent"]
    .value_counts()
    .sort_index()
)

augmented_vectorizer = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95
)

X_train_aug = augmented_vectorizer.fit_transform(
    augmented_train["processed_text"]
)

X_test_aug = augmented_vectorizer.transform(
    test_original["processed_text"]
)

y_train_aug = augmented_train["fraudulent"].astype(int)

augmented_model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=42
)

augmented_model.fit(X_train_aug, y_train_aug)

augmented_pred = augmented_model.predict(X_test_aug)
augmented_prob = augmented_model.predict_proba(
    X_test_aug
)[:, 1]


# ---------------------------------------------------------
# 7. EVALUATION FUNCTION
# ---------------------------------------------------------

def evaluate(name, y_true, pred, prob):

    cm = confusion_matrix(y_true, pred)

    tn, fp, fn, tp = cm.ravel()

    return {
        "Model": name,
        "Accuracy": accuracy_score(y_true, pred),
        "Precision": precision_score(
            y_true,
            pred,
            zero_division=0
        ),
        "Recall": recall_score(
            y_true,
            pred,
            zero_division=0
        ),
        "F1": f1_score(
            y_true,
            pred,
            zero_division=0
        ),
        "ROC_AUC": roc_auc_score(y_true, prob),
        "True_Negatives": tn,
        "False_Positives": fp,
        "False_Negatives": fn,
        "True_Positives": tp
    }


baseline_results = evaluate(
    "Baseline EMSCAD",
    y_test,
    baseline_pred,
    baseline_prob
)

augmented_results = evaluate(
    "EMSCAD + 10K Fake",
    y_test,
    augmented_pred,
    augmented_prob
)

results = pd.DataFrame([
    baseline_results,
    augmented_results
])


# ---------------------------------------------------------
# 8. DISPLAY RESULTS
# ---------------------------------------------------------

print("\n")
print("=" * 65)
print("MODEL COMPARISON")
print("=" * 65)

display_columns = [
    "Model",
    "Accuracy",
    "Precision",
    "Recall",
    "F1",
    "ROC_AUC",
    "False_Positives",
    "False_Negatives"
]

display = results[display_columns].copy()

for column in [
    "Accuracy",
    "Precision",
    "Recall",
    "F1",
    "ROC_AUC"
]:
    display[column] = (
        display[column] * 100
    ).round(2)

print(display.to_string(index=False))


# ---------------------------------------------------------
# 9. SAVE EXPERIMENTAL MODEL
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
    augmented_model,
    MODEL_OUT
)

joblib.dump(
    augmented_vectorizer,
    VECTORIZER_OUT
)

results.to_csv(
    RESULT_OUT,
    index=False
)


print("\n" + "=" * 65)
print("EXPERIMENT COMPLETED")
print("=" * 65)

print("\nExperimental model saved:")
print(MODEL_OUT)

print("\nExperimental vectorizer saved:")
print(VECTORIZER_OUT)

print("\nComparison saved:")
print(RESULT_OUT)

print("\nIMPORTANT:")
print("Your current JobSafe AI production model was NOT replaced.")
print("We will compare results before deciding anything.")
