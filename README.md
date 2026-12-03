# 🛡️ JobSafe AI
## Fake Job Posting Detection Using Machine Learning & NLP

JobSafe AI is a Machine Learning and Natural Language Processing based web application designed to detect suspicious and fraudulent online job advertisements.

The system predicts whether a job advertisement is:

- ✅ REAL JOB
- ⚠️ FAKE JOB

The final system uses **TF-IDF** text features and an **Improved Logistic Regression model**.

---

# 📌 Project Overview

Online recruitment platforms are widely used by job seekers, but fake job advertisements can be used to:

- Collect registration or processing fees
- Steal personal information
- Request bank information
- Redirect users to WhatsApp or Telegram scams
- Advertise unrealistic salaries
- Offer jobs without interviews
- Misuse identity documents

JobSafe AI provides an intelligent screening system that helps users identify suspicious job advertisements before applying.

---

# 📊 Dataset

## Original EMSCAD Dataset

The main benchmark dataset is:

**EMSCAD - Employment Scam Aegean Dataset**

Total original job postings:

**17,880**

Class distribution:

- Real Jobs: **17,014**
- Fake Jobs: **866**

The original EMSCAD dataset contains 18 columns including:

- Job ID
- Title
- Location
- Department
- Salary Range
- Company Profile
- Description
- Requirements
- Benefits
- Telecommuting
- Has Company Logo
- Has Questions
- Employment Type
- Required Experience
- Required Education
- Industry
- Function
- Fraudulent

---

# ➕ Additional Fake Job Dataset

An additional dataset containing:

**10,000 Fake Job Postings**

was used for model-improvement experiments.

All records in this dataset have:

```text
fraudulent = 1
```

Different quantities of additional fake jobs were tested:

```text
500
1,000
2,000
5,000
10,000
```

The final improved model uses:

**1,000 additional fake-job training samples**

because this configuration produced the best balance between precision, recall and F1 score.

---

# 🌐 LinkedIn External Dataset

A large LinkedIn job-posting dataset containing:

**123,849 job postings**

was also added for large-scale external testing.

Important:

The LinkedIn dataset does **not** contain verified REAL/FAKE labels.

Therefore:

- It is not used to calculate accuracy.
- It is not treated as a labeled benchmark.
- It is used only to analyze model behaviour on modern job postings.

---

# 🧹 NLP Preprocessing

The project performs Natural Language Processing before prediction.

Main preprocessing operations include:

1. Combining important job text fields
2. Converting text to lowercase
3. Removing HTML tags
4. Removing URLs
5. Removing email addresses
6. Removing unnecessary symbols
7. Removing stopwords
8. Applying stemming
9. Removing extra spaces

The following fields are combined:

- Job Title
- Company Profile
- Job Description
- Requirements
- Benefits

---

# 🔢 Feature Extraction

The project uses:

**TF-IDF - Term Frequency Inverse Document Frequency**

TF-IDF converts cleaned text into numerical features that can be processed by the Machine Learning model.

Configuration:

- Maximum features: **5000**
- Unigrams and bigrams
- Minimum document frequency filtering
- Maximum document frequency filtering

---

# 🤖 Machine Learning Models

The project evaluated:

- Logistic Regression
- Random Forest
- Improved Logistic Regression with additional fake-job samples

The final active model is:

## Improved Logistic Regression

The improved model uses the original EMSCAD training data plus:

**1,000 additional fake-job training samples**

---

# 📈 Baseline Logistic Regression Performance

| Metric | Result |
|---|---:|
| Accuracy | 96.64% |
| Precision | 60.56% |
| Fake Job Recall | 87.86% |
| F1 Score | 71.70% |
| ROC-AUC | 97.82% |

Confusion Matrix:

```text
[[3304, 99],
 [21, 152]]
```

---

# 🚀 Improved Logistic Regression Performance

The final active model produced:

| Metric | Result |
|---|---:|
| Accuracy | **98.01%** |
| Precision | **77.13%** |
| Fake Job Recall | **83.82%** |
| F1 Score | **80.33%** |
| ROC-AUC | **97.71%** |

Confusion Matrix:

```text
[[3360, 43],
 [28, 145]]
```

Important improvements:

```text
Accuracy:
96.64% → 98.01%

Precision:
60.56% → 77.13%

F1 Score:
71.70% → 80.33%

False Positives:
99 → 43
```

Fake-job recall decreased slightly:

```text
87.86% → 83.82%
```

but the new model provides a much better overall balance between fake-job detection and false alarms.

---

# 🌲 Random Forest Performance

| Metric | Result |
|---|---:|
| Accuracy | 97.79% |
| Precision | 98.96% |
| Fake Job Recall | 54.91% |
| F1 Score | 70.63% |
| ROC-AUC | 98.88% |

Confusion Matrix:

```text
[[3402, 1],
 [78, 95]]
```

Random Forest provides very high precision but lower fake-job recall.

The final application therefore uses:

**Improved Logistic Regression**

---

# 🧪 Additional Data Experiment

Different quantities of extra fake-job data were tested.

| Extra Fake Jobs | Accuracy | Precision | Recall | F1 | ROC-AUC | False Positives | False Negatives |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 96.64% | 60.56% | 87.86% | 71.70% | 97.82% | 99 | 21 |
| 500 | 97.57% | 70.87% | 84.39% | 77.04% | 97.74% | 60 | 27 |
| **1,000** | **98.01%** | **77.13%** | **83.82%** | **80.33%** | **97.71%** | **43** | **28** |
| 2,000 | 98.32% | 91.24% | 72.25% | 80.65% | 97.60% | 12 | 48 |
| 5,000 | 97.60% | 95.79% | 52.60% | 67.91% | 97.45% | 4 | 82 |
| 10,000 | 96.84% | 98.39% | 35.26% | 51.91% | 97.20% | 1 | 112 |

Although 2,000 additional fake jobs achieved a slightly higher F1 score, fake-job recall dropped considerably.

Therefore:

**+1,000 fake jobs was selected as the final configuration.**

---

# 🌐 123K LinkedIn External Screening Test

The previous model and improved model were tested on the large LinkedIn dataset.

## Previous Model

```text
REAL JOB : 104,734
FAKE JOB : 19,114
```

## Improved +1000 Model

```text
Total Rows  : 123,849
Tested Jobs : 123,848
REAL JOB    : 116,037
FAKE JOB    : 7,811
Skipped     : 1

Real % : 93.69%
Fake % : 6.31%
```

The improved model produced:

```text
11,303 fewer FAKE predictions
```

compared with the previous model.

Important:

The LinkedIn dataset does not contain verified REAL/FAKE ground-truth labels.

Therefore, **6.31% is not an accuracy or error rate**.

---

# ✨ Main Features

JobSafe AI currently includes:

- User Registration
- User Login
- Secure Password Hashing
- User Dashboard
- Improved Fake Job Prediction
- Real Job Prediction
- Fraud Probability
- Real Job Probability
- Fraud Indicator Detection
- LinkedIn Verification
- Prediction History
- PDF Prediction Reports
- Automatic Fake Job Warning Email
- Admin Dashboard
- Admin User Management
- Admin Prediction Management
- Search and Filtering
- Android / Mobile Access
- SQLite Database
- Session Management
- Error Handling
- Large Dataset Batch Testing
- Model Comparison Experiments
- External LinkedIn Dataset Testing

---

# 🔍 Fake Job Detection

The user enters:

- Job Title
- Company Profile
- LinkedIn URL - Optional
- Job Description
- Requirements
- Benefits

Processing flow:

```text
Job Information
      ↓
NLP Preprocessing
      ↓
TF-IDF
      ↓
Improved Logistic Regression
      ↓
REAL JOB / FAKE JOB
      ↓
Fraud & Real Probabilities
```

---

# ⚠️ Fraud Indicators

JobSafe AI also checks suspicious phrases including:

- Registration Fee
- Processing Fee
- Security Deposit
- Application Fee
- Training Fee
- Pay First
- Earn Daily
- WhatsApp
- Telegram
- Guaranteed Visa Sponsorship
- Bank Details Request
- No Interview
- Immediate Joining

Important:

Fraud indicators provide additional explanations only.

They:

**do not directly change the Machine Learning prediction or probability.**

---

# 🔗 LinkedIn Verification

Users can optionally provide a LinkedIn company or profile URL.

The application validates the URL and displays it on the result page.

LinkedIn information is used only for:

**manual verification**

It does not change the ML prediction.

---

# 📄 PDF Prediction Report

Users can download a PDF report for saved predictions.

The PDF contains:

- User information
- Prediction date
- Job Title
- Company Profile
- Description
- Requirements
- Benefits
- LinkedIn Verification URL
- REAL / FAKE prediction
- Fraud Probability
- Real Job Probability
- Fraud Indicators
- Safety Guidance
- Disclaimer

The PDF uses the prediction already stored in the database.

The ML model is not run again when generating the report.

---

# 📧 Automatic Fake Job Email Alert

When the system predicts:

```text
FAKE JOB
```

JobSafe AI automatically sends a warning email to the logged-in user's registered email address.

The warning email contains:

- Job Title
- FAKE JOB warning
- Fraud Probability
- Safety instructions

Users are advised:

- Never pay registration fees without verification
- Never pay processing fees without verification
- Never share OTPs
- Never share passwords
- Avoid immediately sharing bank information
- Avoid immediately sharing sensitive identity documents
- Verify the employer through official sources

Email is sent using:

**Gmail SMTP**

Configuration:

```text
smtp.gmail.com
Port 465
SMTP SSL
```

If the email cannot be sent, the website continues normally and logs the email error.

---

# 🔐 Environment Variables

Sensitive email credentials are stored inside:

```text
.env
```

Example:

```env
EMAIL_ADDRESS=yourgmail@gmail.com
EMAIL_APP_PASSWORD=your_google_app_password
```

Use a Google:

**App Password**

Do not use the normal Gmail password.

Never publicly share:

```text
.env
.jobsafe_secret_key
```

---

# 📁 Important Project Structure

```text
FAKE_JOB_DETECTION_PROJECT/
│
├── app.py
├── README.md
├── requirements.txt
├── make_admin.py
├── reset_admin_password.py
│
├── batch_test_linkedin.py
├── prepare_combined_dataset.py
├── clean_combined_dataset.py
├── test_extra_fake_sizes.py
├── train_augmented_experiment.py
├── train_improved_1000_model.py
├── test_improved_on_linkedin.py
│
├── dataset/
│   ├── fake_job_postings.csv
│   ├── cleaned_fake_job_postings.csv
│   ├── combined_training_candidate.csv
│   ├── combined_training_cleaned.csv
│   │
│   ├── fake_10k/
│   │   ├── Fake Postings.csv
│   │   └── selected_1000_fake_training.csv
│   │
│   └── linkedin_124k/
│       ├── postings.csv
│       ├── companies.csv
│       ├── benefits.csv
│       ├── job_industries.csv
│       ├── job_skills.csv
│       ├── salaries.csv
│       ├── industries.csv
│       ├── skills.csv
│       ├── linkedin_jobs_prepared.csv
│       ├── linkedin_jobs_predictions.csv
│       └── linkedin_jobs_improved_predictions.csv
│
├── models/
│   ├── best_model.pkl
│   ├── tfidf_vectorizer.pkl
│   ├── improved_1000_logistic_model.pkl
│   ├── improved_1000_tfidf_vectorizer.pkl
│   ├── best_model_BACKUP_BEFORE_IMPROVED.pkl
│   ├── tfidf_vectorizer_BACKUP_BEFORE_IMPROVED.pkl
│   ├── logistic_regression_model.pkl
│   └── random_forest_model.pkl
│
├── database/
│   └── fake_job_detection.db
│
├── utils/
│   ├── __init__.py
│   ├── preprocessing.py
│   └── model_utils.py
│
├── templates/
│   ├── index.html
│   ├── login.html
│   ├── register.html
│   ├── dashboard.html
│   ├── predict.html
│   ├── result.html
│   ├── history.html
│   │
│   ├── admin/
│   │   ├── admin_dashboard.html
│   │   ├── users.html
│   │   └── predictions.html
│   │
│   └── errors/
│       ├── 404.html
│       └── 500.html
│
├── static/
│   ├── css/
│   ├── js/
│   └── images/
│
├── results/
│   ├── model_comparison.csv
│   ├── augmented_model_comparison.csv
│   ├── extra_fake_size_comparison.csv
│   ├── improved_1000_model_results.csv
│   ├── confusion_matrices/
│   ├── graphs/
│   └── roc_curves/
│
└── reports/
```

---

# ⚙️ Installation

Install dependencies:

```powershell
pip install -r requirements.txt
```

---

# 📦 Main Python Libraries

The project uses:

- Flask
- Werkzeug
- Pandas
- NumPy
- Scikit-learn
- NLTK
- Matplotlib
- Seaborn
- Joblib
- ReportLab
- python-dotenv

---

# ▶️ Run JobSafe AI

Open the main project:

```powershell
cd C:\Users\ASUS\Desktop\FAKE_JOB_DETECTION_PROJECT
```

Run:

```powershell
python app.py
```

Expected Terminal output includes:

```text
ML model and TF-IDF vectorizer loaded successfully!
Database tables created successfully!

Email Alert:
Configured
```

Laptop:

```text
http://127.0.0.1:5000
```

---

# 📱 Android / Mobile Access

Flask runs using:

```python
host="0.0.0.0"
port=5000
```

Laptop and phone must be connected to the same Wi-Fi.

The Terminal displays the local network IP.

Example:

```text
http://192.168.x.x:5000
```

---

# 👤 User Workflow

```text
Home
  ↓
Register
  ↓
Login
  ↓
Dashboard
  ↓
Check Job
  ↓
Enter Job Details
  ↓
NLP Preprocessing
  ↓
TF-IDF Feature Extraction
  ↓
Improved Logistic Regression
  ↓
REAL JOB / FAKE JOB
  ↓
Probability Result
  ↓
Fraud Indicators
  ↓
Email Alert if FAKE JOB
  ↓
PDF Report
  ↓
Prediction History
```

---

# 👨‍💼 Admin Module

Admin users can:

- View total users
- View total predictions
- View real-job predictions
- View fake-job predictions
- Search predictions
- View prediction information
- Download PDF reports
- Delete users
- Manage prediction records

---

# 💾 Database

JobSafe AI uses:

**SQLite**

Main tables:

```text
users
predictions
```

Prediction records contain:

- User ID
- Job information
- LinkedIn URL
- Prediction
- Fraud Probability
- Real Probability
- Prediction Date

---

# 🔐 Security

Security features include:

- Password hashing
- Login sessions
- Role-based access
- User/Admin authorization
- Environment variables
- Secret-key protection
- Input validation
- LinkedIn URL validation
- Protected PDF downloads
- Email failure handling

Sensitive files:

```text
.env
.jobsafe_secret_key
```

must never be publicly uploaded or shared.

---

# 🧪 Example Fake Job

```text
Title:
Urgent Work From Home Data Entry

Company Profile:
Online company hiring immediately for remote work.

Description:
Immediate joining.
No interview required.
Contact through WhatsApp or Telegram.
Pay a registration fee before starting.

Requirements:
No experience required.
Provide bank account details.

Benefits:
Weekly payment and guaranteed high income.
```

Example improved-model result during testing:

```text
Prediction:
FAKE JOB

Fraud Probability:
96.70%

Real Probability:
3.30%
```

The actual result always depends on the complete job information entered by the user.

---

# 🧪 Example Real Job

```text
Title:
Software Engineer

Company Profile:
Established technology company providing software solutions.

Description:
Develop, test and maintain web applications.

Requirements:
Bachelor's degree in Computer Science.
Knowledge of Python, Java, SQL and web development.

Benefits:
Health insurance, paid leave and professional development.
```

Example improved-model result during testing:

```text
Prediction:
REAL JOB

Fraud Probability:
15.56%

Real Probability:
84.44%
```

---

# ⚠️ Disclaimer

JobSafe AI is a Machine Learning based screening tool.

A prediction of:

```text
FAKE JOB
```

does not legally prove that an advertisement is fraudulent.

A prediction of:

```text
REAL JOB
```

does not guarantee that an advertisement is genuine.

Always verify jobs using:

- Official company websites
- Trusted recruitment platforms
- Official company email domains
- Verified contact information
- LinkedIn or professional sources

Never send money or sensitive personal information before verifying the employer.

---

# 🎓 Project Type

**Bachelor of Engineering Major Project**

Project Title:

**Fake Job Posting Detection Using Machine Learning & NLP**

Application Name:

**JobSafe AI**

---

# ✅ Current Project Status

- Improved Machine Learning Model — ✅ Completed
- NLP Preprocessing — ✅ Completed
- Flask Web Application — ✅ Completed
- User Authentication — ✅ Completed
- Admin Module — ✅ Completed
- Prediction History — ✅ Completed
- Fraud Indicators — ✅ Completed
- LinkedIn Verification — ✅ Completed
- PDF Prediction Report — ✅ Completed
- Automatic Fake Job Email Alert — ✅ Completed
- Android Access — ✅ Completed
- Additional Fake Dataset Experiment — ✅ Completed
- +1000 Improved Model — ✅ Completed
- 123K LinkedIn External Test — ✅ Completed
- Dashboard Updated — ✅ Completed
- Secure Backup — ✅ Completed

---

# 🛡️ JobSafe AI

**AI Powered Fake Job Detection Using Machine Learning & NLP**