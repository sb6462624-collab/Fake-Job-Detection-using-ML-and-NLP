import re

from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


# Create stemmer
stemmer = PorterStemmer()

# Load English stop words
stop_words = set(ENGLISH_STOP_WORDS)


def clean_text(text):
    """
    Clean and preprocess job posting text.

    Steps:
    1. Convert text to lowercase
    2. Remove HTML tags
    3. Remove URLs
    4. Remove email addresses
    5. Remove numbers and special characters
    6. Remove extra spaces
    7. Remove stopwords
    8. Apply stemming
    """

    # Convert input to string
    text = str(text)

    # Convert to lowercase
    text = text.lower()

    # Remove HTML tags
    text = re.sub(r"<.*?>", " ", text)

    # Remove URLs
    text = re.sub(r"http\S+|www\S+", " ", text)

    # Remove email addresses
    text = re.sub(r"\S+@\S+", " ", text)

    # Keep only alphabetic characters
    text = re.sub(r"[^a-zA-Z\s]", " ", text)

    # Remove extra whitespace
    text = re.sub(r"\s+", " ", text).strip()

    # Split text into words
    words = text.split()

    # Remove stopwords and apply stemming
    cleaned_words = []

    for word in words:

        if word not in stop_words and len(word) > 2:

            stemmed_word = stemmer.stem(word)

            cleaned_words.append(stemmed_word)

    # Join words back into one string
    cleaned_text = " ".join(cleaned_words)

    return cleaned_text


def combine_job_text(
    title="",
    company_profile="",
    description="",
    requirements="",
    benefits=""
):
    """
    Combine different job posting fields
    into a single text string.
    """

    combined_text = (
        str(title) + " " +
        str(company_profile) + " " +
        str(description) + " " +
        str(requirements) + " " +
        str(benefits)
    )

    return combined_text


def preprocess_job(
    title="",
    company_profile="",
    description="",
    requirements="",
    benefits=""
):
    """
    Combine job fields and clean the text.

    This function will be used by the Flask app
    before sending data to the ML model.
    """

    combined_text = combine_job_text(
        title=title,
        company_profile=company_profile,
        description=description,
        requirements=requirements,
        benefits=benefits
    )

    cleaned_text = clean_text(combined_text)

    return cleaned_text


# Test this file directly
if __name__ == "__main__":

    sample_job = """
    URGENT WORK FROM HOME JOB!!!

    Earn huge money immediately.

    No experience required.

    Pay registration fee now.

    Contact us through WhatsApp.
    """

    result = clean_text(sample_job)

    print("Original Text:")
    print(sample_job)

    print("\nCleaned Text:")
    print(result)

    print("\nPreprocessing module is working successfully!")