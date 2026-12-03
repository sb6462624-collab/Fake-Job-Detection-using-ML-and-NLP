import os
import joblib

from utils.preprocessing import preprocess_job


# =========================================================
# PROJECT PATHS
# =========================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "best_model.pkl"
)

VECTORIZER_PATH = os.path.join(
    BASE_DIR,
    "models",
    "tfidf_vectorizer.pkl"
)


# =========================================================
# LOAD MODEL AND VECTORIZER
# =========================================================

try:

    model = joblib.load(
        MODEL_PATH
    )

    vectorizer = joblib.load(
        VECTORIZER_PATH
    )

    print(
        "ML model and TF-IDF vectorizer loaded successfully!"
    )

except Exception as error:

    print(
        "Error loading model files:"
    )

    print(error)

    model = None
    vectorizer = None


# =========================================================
# FRAUD INDICATORS
# =========================================================

FRAUD_INDICATORS = {

    "Registration Fee": [
        "registration fee",
        "registration fees"
    ],

    "Processing Fee": [
        "processing fee",
        "processing fees"
    ],

    "Security Deposit": [
        "security deposit"
    ],

    "Application Fee": [
        "application fee",
        "application fees"
    ],

    "Training Fee": [
        "training fee",
        "training fees"
    ],

    "Pay First": [
        "pay first",
        "pay before",
        "payment before joining"
    ],

    "Earn Daily": [
        "earn daily",
        "daily earning",
        "daily income"
    ],

    "WhatsApp": [
        "whatsapp"
    ],

    "Telegram": [
        "telegram"
    ],

    "Guaranteed Visa Sponsorship": [
        "visa sponsorship guaranteed",
        "guaranteed visa sponsorship",
        "guaranteed visa"
    ],

    "Bank Details Request": [
        "bank details",
        "bank account details",
        "account number"
    ],

    "No Interview": [
        "no interview",
        "without interview"
    ],

    "Immediate Joining": [
        "join immediately",
        "immediate joining"
    ]
}


# =========================================================
# FRAUD INDICATOR FUNCTION
# =========================================================

def detect_fraud_indicators(text):

    text = str(text).lower()

    detected = []

    for indicator_name, phrases in FRAUD_INDICATORS.items():

        for phrase in phrases:

            if phrase in text:

                detected.append(
                    indicator_name
                )

                break

    return detected


# =========================================================
# PREDICTION FUNCTION
# =========================================================

def predict_job(
    title="",
    company_profile="",
    description="",
    requirements="",
    benefits=""
):

    # -----------------------------------------------------
    # CHECK MODEL
    # -----------------------------------------------------

    if model is None or vectorizer is None:

        raise Exception(
            "Model or TF-IDF vectorizer could not be loaded."
        )


    # -----------------------------------------------------
    # COMBINE ORIGINAL TEXT
    # -----------------------------------------------------

    original_text = (
        str(title) + " " +
        str(company_profile) + " " +
        str(description) + " " +
        str(requirements) + " " +
        str(benefits)
    )


    # -----------------------------------------------------
    # DETECT FRAUD INDICATORS
    # -----------------------------------------------------

    fraud_indicators = detect_fraud_indicators(
        original_text
    )


    # -----------------------------------------------------
    # PREPROCESS TEXT
    # -----------------------------------------------------

    cleaned_text = preprocess_job(
        title=title,
        company_profile=company_profile,
        description=description,
        requirements=requirements,
        benefits=benefits
    )


    if not cleaned_text.strip():

        raise ValueError(
            "Job information cannot be empty."
        )


    # -----------------------------------------------------
    # TF-IDF TRANSFORMATION
    # -----------------------------------------------------

    job_vector = vectorizer.transform(
        [cleaned_text]
    )


    # -----------------------------------------------------
    # MACHINE LEARNING PREDICTION
    # -----------------------------------------------------

    prediction = int(
        model.predict(
            job_vector
        )[0]
    )


    probabilities = model.predict_proba(
        job_vector
    )[0]


    real_probability = float(
        probabilities[0]
    )


    fraud_probability = float(
        probabilities[1]
    )


    # -----------------------------------------------------
    # FINAL LABEL
    # -----------------------------------------------------

    if prediction == 1:

        label = "FAKE JOB"

    else:

        label = "REAL JOB"


    # -----------------------------------------------------
    # CONVERT PROBABILITIES TO PERCENTAGES
    # -----------------------------------------------------

    fraud_percentage = (
        fraud_probability * 100
    )

    real_percentage = (
        real_probability * 100
    )


    # -----------------------------------------------------
    # RETURN RESULT
    # -----------------------------------------------------

    return {

        "prediction": prediction,

        "label": label,

        "fraud_probability": round(
            fraud_percentage,
            2
        ),

        "real_probability": round(
            real_percentage,
            2
        ),

        # Kept only so current app.py works.
        # No High / Medium / Low Risk is calculated.
        "risk_level": None,

        "cleaned_text": cleaned_text,

        "fraud_indicators": fraud_indicators,

        "indicator_count": len(
            fraud_indicators
        )
    }


# =========================================================
# TEST
# =========================================================

if __name__ == "__main__":

    sample = predict_job(

        title="Urgent Work From Home",

        company_profile="",

        description="""
        Earn daily income.
        No interview required.
        Contact us on WhatsApp.
        """,

        requirements="""
        Pay registration fee first.
        Send bank details.
        """,

        benefits="""
        Immediate joining.
        """
    )


    print(
        "\nPrediction:",
        sample["label"]
    )


    print(
        "Fraud Probability:",
        sample["fraud_probability"],
        "%"
    )


    print(
        "Real Probability:",
        sample["real_probability"],
        "%"
    )


    print(
        "Fraud Indicators:",
        sample["fraud_indicators"]
    )


    print(
        "Indicator Count:",
        sample["indicator_count"]
    )