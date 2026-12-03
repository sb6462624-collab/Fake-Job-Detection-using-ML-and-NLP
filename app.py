import io
import os
import sqlite3
import socket
import secrets
import smtplib

import pandas as pd

from datetime import timedelta
from functools import wraps
from urllib.parse import urlparse
from xml.sax.saxutils import escape
from email.message import EmailMessage

from dotenv import load_dotenv

from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    session,
    flash,
    send_file
)

from werkzeug.security import (
    generate_password_hash,
    check_password_hash
)

from werkzeug.utils import secure_filename

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import (
    getSampleStyleSheet,
    ParagraphStyle
)
from reportlab.lib.units import mm

from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle
)

from utils.model_utils import (
    predict_job,
    detect_fraud_indicators
)


# =========================================================
# PROJECT PATH
# =========================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)


# =========================================================
# LOAD ENVIRONMENT VARIABLES
# =========================================================

ENV_PATH = os.path.join(
    BASE_DIR,
    ".env"
)

load_dotenv(
    ENV_PATH
)


# =========================================================
# EMAIL SETTINGS
# =========================================================

# FIRST GMAIL SENDER

EMAIL_ADDRESS_1 = os.getenv(
    "EMAIL_ADDRESS_1",
    ""
).strip()

EMAIL_APP_PASSWORD_1 = os.getenv(
    "EMAIL_APP_PASSWORD_1",
    ""
).replace(
    " ",
    ""
).strip()


# SECOND GMAIL SENDER

EMAIL_ADDRESS_2 = os.getenv(
    "EMAIL_ADDRESS_2",
    ""
).strip()

EMAIL_APP_PASSWORD_2 = os.getenv(
    "EMAIL_APP_PASSWORD_2",
    ""
).replace(
    " ",
    ""
).strip()


# THIRD ALERT EMAIL
# Only receives the warning.
# No App Password needed.

ALERT_EMAIL_3 = os.getenv(
    "ALERT_EMAIL_3",
    ""
).strip()


# Compatibility with existing startup code

EMAIL_ADDRESS = EMAIL_ADDRESS_1
EMAIL_APP_PASSWORD = EMAIL_APP_PASSWORD_1


# =========================================================
# SECRET KEY SECURITY
# =========================================================

SECRET_KEY_FILE = os.path.join(
    BASE_DIR,
    ".jobsafe_secret_key"
)


def get_secret_key():

    environment_key = os.environ.get(
        "JOBSAFE_SECRET_KEY"
    )

    if environment_key:

        return environment_key

    if os.path.exists(
        SECRET_KEY_FILE
    ):

        with open(
            SECRET_KEY_FILE,
            "r",
            encoding="utf-8"
        ) as file:

            saved_key = file.read().strip()

            if saved_key:

                return saved_key

    new_key = secrets.token_hex(
        32
    )

    with open(
        SECRET_KEY_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            new_key
        )

    return new_key


# =========================================================
# APP SETUP
# =========================================================

app = Flask(
    __name__
)

app.secret_key = get_secret_key()


# =========================================================
# SESSION SECURITY
# =========================================================

app.config[
    "SESSION_COOKIE_HTTPONLY"
] = True

app.config[
    "SESSION_COOKIE_SAMESITE"
] = "Lax"

app.permanent_session_lifetime = timedelta(
    minutes=30
)


# =========================================================
# FILE UPLOAD LIMIT
# =========================================================

app.config[
    "MAX_CONTENT_LENGTH"
] = 50 * 1024 * 1024


# =========================================================
# DATABASE PATH
# =========================================================

DATABASE_PATH = os.path.join(
    BASE_DIR,
    "database",
    "fake_job_detection.db"
)


# =========================================================
# BATCH RESULT SETTINGS
# =========================================================

BATCH_RESULTS_DIR = os.path.join(
    BASE_DIR,
    "reports",
    "batch_results"
)

MAX_BATCH_ROWS = 25000


# =========================================================
# GET LOCAL IP ADDRESS
# =========================================================

def get_local_ip():

    try:

        sock = socket.socket(
            socket.AF_INET,
            socket.SOCK_DGRAM
        )

        sock.connect(
            (
                "8.8.8.8",
                80
            )
        )

        local_ip = sock.getsockname()[0]

        sock.close()

        return local_ip

    except Exception:

        return "127.0.0.1"


# =========================================================
# LINKEDIN URL VALIDATION
# =========================================================

def normalize_linkedin_url(
    linkedin_url
):

    linkedin_url = (
        linkedin_url or ""
    ).strip()

    if not linkedin_url:

        return ""

    if not linkedin_url.startswith(
        (
            "http://",
            "https://"
        )
    ):

        linkedin_url = (
            "https://"
            +
            linkedin_url
        )

    try:

        parsed_url = urlparse(
            linkedin_url
        )

        hostname = (
            parsed_url.hostname
            or
            ""
        ).lower()

        if parsed_url.scheme not in (
            "http",
            "https"
        ):

            return None

        if not (
            hostname == "linkedin.com"
            or
            hostname.endswith(
                ".linkedin.com"
            )
        ):

            return None

        if len(
            linkedin_url
        ) > 500:

            return None

        return linkedin_url

    except Exception:

        return None


# =========================================================
# CSV TEXT SAFETY
# =========================================================

def csv_text(
    value
):

    if value is None:

        return ""

    try:

        if pd.isna(
            value
        ):

            return ""

    except Exception:

        pass

    return str(
        value
    ).strip()


# =========================================================
# DATABASE CONNECTION
# =========================================================

def get_db_connection():

    connection = sqlite3.connect(
        DATABASE_PATH
    )

    connection.row_factory = sqlite3.Row

    return connection


# =========================================================
# CREATE DATABASE
# =========================================================

def create_database():

    os.makedirs(
        os.path.join(
            BASE_DIR,
            "database"
        ),
        exist_ok=True
    )

    os.makedirs(
        BATCH_RESULTS_DIR,
        exist_ok=True
    )

    connection = get_db_connection()

    cursor = connection.cursor()


    # =====================================================
    # USERS TABLE
    # =====================================================

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            name TEXT NOT NULL,

            email TEXT UNIQUE NOT NULL,

            password TEXT NOT NULL,

            role TEXT NOT NULL DEFAULT 'user',

            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)


    columns = cursor.execute(
        "PRAGMA table_info(users)"
    ).fetchall()

    column_names = [

        column["name"]

        for column in columns

    ]

    if "role" not in column_names:

        cursor.execute("""
            ALTER TABLE users

            ADD COLUMN role TEXT

            NOT NULL DEFAULT 'user'
        """)


    # =====================================================
    # PREDICTIONS TABLE
    # =====================================================

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS predictions (

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            user_id INTEGER,

            title TEXT,

            company_profile TEXT,

            description TEXT,

            requirements TEXT,

            benefits TEXT,

            linkedin_url TEXT,

            prediction TEXT,

            fraud_probability REAL,

            real_probability REAL,

            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

            FOREIGN KEY (user_id)
            REFERENCES users(id)
        )
    """)


    prediction_columns = cursor.execute(
        "PRAGMA table_info(predictions)"
    ).fetchall()

    prediction_column_names = [

        column["name"]

        for column in prediction_columns

    ]

    if "linkedin_url" not in prediction_column_names:

        cursor.execute("""
            ALTER TABLE predictions

            ADD COLUMN linkedin_url TEXT
        """)

    connection.commit()

    connection.close()

    print(
        "Database tables created successfully!"
    )


# =========================================================
# SEND FAKE JOB WARNING EMAIL
# =========================================================

def send_fake_job_warning_email(
    recipient_email,
    user_name,
    job_title,
    fraud_probability
):

    # =====================================================
    # AVAILABLE GMAIL SENDERS
    # =====================================================

    senders = []


    if (
        EMAIL_ADDRESS_1
        and
        EMAIL_APP_PASSWORD_1
    ):

        senders.append(
            (
                EMAIL_ADDRESS_1,
                EMAIL_APP_PASSWORD_1
            )
        )


    if (
        EMAIL_ADDRESS_2
        and
        EMAIL_APP_PASSWORD_2
    ):

        duplicate_sender = any(

            sender_email.lower()
            ==
            EMAIL_ADDRESS_2.lower()

            for sender_email, _
            in senders

        )


        if not duplicate_sender:

            senders.append(
                (
                    EMAIL_ADDRESS_2,
                    EMAIL_APP_PASSWORD_2
                )
            )


    if not senders:

        app.logger.error(
            "Fake job warning email not sent: "
            "No Gmail sender is configured."
        )

        return False


    # =====================================================
    # RECIPIENT EMAILS
    # =====================================================

    recipients = []


    possible_recipients = [

        recipient_email,

        EMAIL_ADDRESS_1,

        EMAIL_ADDRESS_2,

        ALERT_EMAIL_3

    ]


    for email_address in possible_recipients:

        email_address = (
            email_address
            or
            ""
        ).strip()


        if not email_address:

            continue


        already_added = any(

            saved_email.lower()
            ==
            email_address.lower()

            for saved_email in recipients

        )


        if not already_added:

            recipients.append(
                email_address
            )


    if not recipients:

        app.logger.error(
            "Fake job warning email not sent: "
            "No recipient email found."
        )

        return False


    # =====================================================
    # EMAIL CONTENT
    # =====================================================

    safe_user_name = (
        user_name
        or
        "JobSafe AI User"
    )


    safe_job_title = (
        job_title
        or
        "Submitted Job Posting"
    )


    try:

        fraud_value = float(
            fraud_probability
        )

    except (
        TypeError,
        ValueError
    ):

        fraud_value = 0.0


    email_body = f"""
Hello {safe_user_name},

JobSafe AI detected a potentially fraudulent job posting.

Job Title:
{safe_job_title}

Prediction:
FAKE JOB

Fraud Probability:
{fraud_value:.2f}%

WARNING:

The job posting you checked appears suspicious.

Please:

- Do not pay any registration fee.
- Do not pay processing or training fees.
- Do not share bank account details.
- Do not share OTPs or passwords.
- Do not immediately send sensitive identity documents.
- Verify the employer using the official company website.
- Verify recruiter information using trusted sources.

This warning was automatically generated because
JobSafe AI classified the submitted advertisement as FAKE JOB.

Machine Learning predictions are screening information
and are not absolute proof that a job is fraudulent.

Stay safe,

JobSafe AI
Fake Job Detection Using Machine Learning & NLP
"""


    # =====================================================
    # SEND TO ALL RECIPIENTS
    # =====================================================

    sent_count = 0


    for current_recipient in recipients:

        selected_sender = None


        # Try to use a different Gmail as sender
        # when recipient itself is one of the senders.

        for (
            sender_email,
            sender_password
        ) in senders:


            if (
                sender_email.lower()
                !=
                current_recipient.lower()
            ):

                selected_sender = (
                    sender_email,
                    sender_password
                )

                break


        # Fallback

        if selected_sender is None:

            selected_sender = senders[0]


        sender_email = selected_sender[0]
        sender_password = selected_sender[1]


        try:

            message = EmailMessage()


            message[
                "Subject"
            ] = (
                "JobSafe AI Warning - "
                "Suspicious Job Posting Detected"
            )


            message[
                "From"
            ] = sender_email


            message[
                "To"
            ] = current_recipient


            message.set_content(
                email_body
            )


            with smtplib.SMTP_SSL(
                "smtp.gmail.com",
                465,
                timeout=20
            ) as smtp_server:


                smtp_server.login(
                    sender_email,
                    sender_password
                )


                smtp_server.send_message(
                    message
                )


            sent_count += 1


            app.logger.info(
                "Fake job warning email sent "
                "from %s to %s",
                sender_email,
                current_recipient
            )


        except Exception:

            app.logger.exception(
                "Unable to send fake job warning "
                "from %s to %s",
                sender_email,
                current_recipient
            )


    return (
        sent_count == len(recipients)
        and
        sent_count > 0
    )


# =========================================================
# PDF TEXT SAFETY
# =========================================================

def pdf_text(
    value,
    default="Not provided"
):

    if value is None:

        value = ""

    value = str(
        value
    ).strip()

    if not value:

        value = default

    value = escape(
        value
    )

    value = value.replace(
        "\n",
        "<br/>"
    )

    return value


# =========================================================
# PDF PAGE FOOTER
# =========================================================

def add_pdf_page_number(
    canvas,
    document
):

    canvas.saveState()

    canvas.setFont(
        "Helvetica",
        8
    )

    canvas.setFillColor(
        colors.grey
    )

    canvas.drawString(
        18 * mm,
        10 * mm,
        "JobSafe AI - Fake Job Detection Report"
    )

    canvas.drawRightString(
        A4[0] - (18 * mm),
        10 * mm,
        f"Page {document.page}"
    )

    canvas.restoreState()


# =========================================================
# BUILD PREDICTION PDF REPORT
# =========================================================

def build_prediction_pdf(
    prediction
):

    buffer = io.BytesIO()

    document = SimpleDocTemplate(

        buffer,

        pagesize=A4,

        rightMargin=18 * mm,

        leftMargin=18 * mm,

        topMargin=18 * mm,

        bottomMargin=18 * mm,

        title="JobSafe AI Prediction Report",

        author="JobSafe AI"
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(

        "JobSafeTitle",

        parent=styles["Title"],

        fontName="Helvetica-Bold",

        fontSize=20,

        leading=24,

        alignment=TA_CENTER,

        spaceAfter=6
    )

    subtitle_style = ParagraphStyle(

        "JobSafeSubtitle",

        parent=styles["Normal"],

        fontName="Helvetica",

        fontSize=10,

        textColor=colors.grey,

        alignment=TA_CENTER,

        spaceAfter=14
    )

    heading_style = ParagraphStyle(

        "JobSafeHeading",

        parent=styles["Heading2"],

        fontName="Helvetica-Bold",

        fontSize=13,

        leading=16,

        spaceBefore=8,

        spaceAfter=7
    )

    body_style = ParagraphStyle(

        "JobSafeBody",

        parent=styles["BodyText"],

        fontName="Helvetica",

        fontSize=9.5,

        leading=14,

        spaceAfter=6
    )

    small_style = ParagraphStyle(

        "JobSafeSmall",

        parent=body_style,

        fontSize=8.5,

        leading=12,

        textColor=colors.grey
    )

    story = []

    story.append(

        Paragraph(

            "JobSafe AI - Prediction Report",

            title_style
        )
    )

    story.append(

        Paragraph(

            "Fake Job Detection Using Machine Learning &amp; NLP",

            subtitle_style
        )
    )


    prediction_label = str(

        prediction[
            "prediction"
        ]

        or

        "Unknown"
    )


    if prediction_label == "FAKE JOB":

        prediction_color = colors.HexColor(
            "#C62828"
        )

    else:

        prediction_color = colors.HexColor(
            "#2E7D32"
        )


    summary_data = [

        [

            Paragraph(
                "<b>Prediction</b>",
                body_style
            ),

            Paragraph(
                "<b>Fraud Probability</b>",
                body_style
            ),

            Paragraph(
                "<b>Real Probability</b>",
                body_style
            )

        ],

        [

            Paragraph(
                f"<b>{pdf_text(prediction_label)}</b>",
                body_style
            ),

            Paragraph(
                (
                    f"<b>"
                    f"{float(prediction['fraud_probability'] or 0):.2f}%"
                    f"</b>"
                ),
                body_style
            ),

            Paragraph(
                (
                    f"<b>"
                    f"{float(prediction['real_probability'] or 0):.2f}%"
                    f"</b>"
                ),
                body_style
            )

        ]

    ]


    summary_table = Table(

        summary_data,

        colWidths=[
            58 * mm,
            58 * mm,
            58 * mm
        ]
    )


    summary_table.setStyle(

        TableStyle(

            [

                (
                    "BACKGROUND",
                    (0, 0),
                    (-1, 0),
                    colors.HexColor(
                        "#EEEEEE"
                    )
                ),

                (
                    "TEXTCOLOR",
                    (0, 1),
                    (0, 1),
                    prediction_color
                ),

                (
                    "ALIGN",
                    (0, 0),
                    (-1, -1),
                    "CENTER"
                ),

                (
                    "VALIGN",
                    (0, 0),
                    (-1, -1),
                    "MIDDLE"
                ),

                (
                    "GRID",
                    (0, 0),
                    (-1, -1),
                    0.5,
                    colors.HexColor(
                        "#CCCCCC"
                    )
                ),

                (
                    "TOPPADDING",
                    (0, 0),
                    (-1, -1),
                    8
                ),

                (
                    "BOTTOMPADDING",
                    (0, 0),
                    (-1, -1),
                    8
                )

            ]

        )

    )

    story.append(
        summary_table
    )

    story.append(
        Spacer(
            1,
            10
        )
    )


    story.append(

        Paragraph(
            "Report Information",
            heading_style
        )

    )


    report_information = [

        [
            "Prediction ID",
            str(
                prediction[
                    "id"
                ]
            )
        ],

        [
            "User",
            prediction[
                "user_name"
            ]
            or
            "Unknown User"
        ],

        [
            "Email",
            prediction[
                "user_email"
            ]
            or
            "Not available"
        ],

        [
            "Prediction Date",
            prediction[
                "created_at"
            ]
            or
            "Not available"
        ]

    ]


    report_information_table = Table(

        [

            [

                Paragraph(
                    f"<b>{pdf_text(row[0])}</b>",
                    body_style
                ),

                Paragraph(
                    pdf_text(
                        row[1]
                    ),
                    body_style
                )

            ]

            for row in report_information

        ],

        colWidths=[
            45 * mm,
            129 * mm
        ]
    )


    report_information_table.setStyle(

        TableStyle(

            [

                (
                    "VALIGN",
                    (0, 0),
                    (-1, -1),
                    "TOP"
                ),

                (
                    "GRID",
                    (0, 0),
                    (-1, -1),
                    0.4,
                    colors.HexColor(
                        "#DDDDDD"
                    )
                ),

                (
                    "BACKGROUND",
                    (0, 0),
                    (0, -1),
                    colors.HexColor(
                        "#F7F7F7"
                    )
                )

            ]

        )

    )

    story.append(
        report_information_table
    )

    story.append(
        Spacer(
            1,
            10
        )
    )


    story.append(

        Paragraph(
            "Submitted Job Information",
            heading_style
        )

    )


    job_details = [

        (
            "Job Title",
            prediction[
                "title"
            ]
        ),

        (
            "Company Profile",
            prediction[
                "company_profile"
            ]
        ),

        (
            "LinkedIn Verification URL",
            prediction[
                "linkedin_url"
            ]
        ),

        (
            "Job Description",
            prediction[
                "description"
            ]
        ),

        (
            "Requirements",
            prediction[
                "requirements"
            ]
        ),

        (
            "Benefits",
            prediction[
                "benefits"
            ]
        )

    ]


    for label, value in job_details:

        story.append(

            Paragraph(
                f"<b>{pdf_text(label)}</b>",
                body_style
            )

        )

        story.append(

            Paragraph(
                pdf_text(
                    value
                ),
                body_style
            )

        )

        story.append(
            Spacer(
                1,
                4
            )
        )


    original_text = " ".join(

        str(
            prediction[field]
            or
            ""
        )

        for field in (

            "title",
            "company_profile",
            "description",
            "requirements",
            "benefits"

        )

    )


    fraud_indicators = detect_fraud_indicators(
        original_text
    )


    story.append(

        Paragraph(
            "Fraud Indicators",
            heading_style
        )

    )


    if fraud_indicators:

        story.append(

            Paragraph(
                (
                    "The rule-based screening component detected "
                    "the following indicator(s):"
                ),
                body_style
            )

        )

        for indicator in fraud_indicators:

            story.append(

                Paragraph(
                    f"- {pdf_text(indicator)}",
                    body_style
                )

            )

    else:

        story.append(

            Paragraph(
                (
                    "No common fraud-related keyword indicators "
                    "were detected."
                ),
                body_style
            )

        )


    story.append(
        Spacer(
            1,
            8
        )
    )


    story.append(

        Paragraph(
            "Verification Guidance",
            heading_style
        )

    )


    guidance_items = [

        (
            "Verify the employer using the official "
            "company or organization website."
        ),

        (
            "Check recruiter email domains and "
            "contact information carefully."
        ),

        (
            "Compare LinkedIn information with official "
            "employer information when a LinkedIn URL "
            "is provided."
        ),

        (
            "Do not pay registration, processing, "
            "training, or security fees without "
            "independent verification."
        ),

        (
            "Do not share passwords, OTPs, bank details, "
            "or sensitive identity documents with "
            "unverified recruiters."
        )

    ]


    for item in guidance_items:

        story.append(

            Paragraph(
                f"- {pdf_text(item)}",
                body_style
            )

        )


    story.append(
        Spacer(
            1,
            8
        )
    )


    story.append(

        Paragraph(
            "Important Disclaimer",
            heading_style
        )

    )


    story.append(

        Paragraph(
            (
                "This report contains the prediction and "
                "probabilities saved by JobSafe AI at the "
                "time the job posting was analyzed. "
                "The system is a screening tool and does not "
                "guarantee that a job is genuine or fraudulent. "
                "LinkedIn information, when provided, is for "
                "manual verification only and does not change "
                "the Machine Learning result. "
                "Always verify important job information through "
                "official and trusted sources."
            ),
            small_style
        )

    )


    document.build(

        story,

        onFirstPage=add_pdf_page_number,

        onLaterPages=add_pdf_page_number

    )


    buffer.seek(
        0
    )

    return buffer


# =========================================================
# USER LOGIN PROTECTION
# =========================================================

def login_required(
    function
):

    @wraps(
        function
    )
    def wrapper(
        *args,
        **kwargs
    ):

        if "user_id" not in session:

            flash(
                "Please login to continue.",
                "warning"
            )

            return redirect(
                url_for(
                    "login"
                )
            )

        return function(
            *args,
            **kwargs
        )

    return wrapper


# =========================================================
# ADMIN PROTECTION
# =========================================================

def admin_required(
    function
):

    @wraps(
        function
    )
    def wrapper(
        *args,
        **kwargs
    ):

        if "user_id" not in session:

            flash(
                "Please login first.",
                "warning"
            )

            return redirect(
                url_for(
                    "login"
                )
            )

        if session.get(
            "user_role"
        ) != "admin":

            flash(
                "Admin access required.",
                "danger"
            )

            return redirect(
                url_for(
                    "dashboard"
                )
            )

        return function(
            *args,
            **kwargs
        )

    return wrapper


# =========================================================
# HOME
# =========================================================

@app.route("/")
def home():

    return render_template(
        "index.html"
    )


# =========================================================
# ABOUT US
# =========================================================

@app.route("/about")
def about():

    return render_template(
        "about.html"
    )


# =========================================================
# REGISTER
# =========================================================

@app.route(
    "/register",
    methods=[
        "GET",
        "POST"
    ]
)
def register():

    if request.method == "POST":

        name = request.form.get(
            "name",
            ""
        ).strip()

        email = request.form.get(
            "email",
            ""
        ).strip().lower()

        password = request.form.get(
            "password",
            ""
        )

        confirm_password = request.form.get(
            "confirm_password",
            ""
        )


        if not name or not email or not password:

            return render_template(
                "register.html",
                error="Please fill all required fields."
            )


        if password != confirm_password:

            return render_template(
                "register.html",
                error="Passwords do not match."
            )


        if len(
            password
        ) < 6:

            return render_template(
                "register.html",
                error=(
                    "Password must contain "
                    "at least 6 characters."
                )
            )


        hashed_password = generate_password_hash(
            password
        )

        connection = None

        try:

            connection = get_db_connection()

            cursor = connection.cursor()

            cursor.execute(
                """
                INSERT INTO users
                (
                    name,
                    email,
                    password,
                    role
                )

                VALUES (?, ?, ?, ?)
                """,

                (
                    name,
                    email,
                    hashed_password,
                    "user"
                )

            )

            connection.commit()

            flash(
                "Registration successful. Please login.",
                "success"
            )

            return redirect(
                url_for(
                    "login"
                )
            )

        except sqlite3.IntegrityError:

            return render_template(
                "register.html",
                error=(
                    "An account with this email "
                    "already exists."
                )
            )

        finally:

            if connection:

                connection.close()


    return render_template(
        "register.html"
    )


# =========================================================
# LOGIN
# =========================================================

@app.route(
    "/login",
    methods=[
        "GET",
        "POST"
    ]
)
def login():

    if request.method == "POST":

        email = request.form.get(
            "email",
            ""
        ).strip().lower()

        password = request.form.get(
            "password",
            ""
        )

        connection = get_db_connection()

        user = connection.execute(
            """
            SELECT *
            FROM users
            WHERE email = ?
            """,
            (
                email,
            )
        ).fetchone()

        connection.close()


        if user and check_password_hash(
            user[
                "password"
            ],
            password
        ):

            session.permanent = True

            session[
                "user_id"
            ] = user[
                "id"
            ]

            session[
                "user_name"
            ] = user[
                "name"
            ]

            session[
                "user_email"
            ] = user[
                "email"
            ]

            session[
                "user_role"
            ] = user[
                "role"
            ]

            flash(
                "Login successful!",
                "success"
            )

            if user[
                "role"
            ] == "admin":

                return redirect(
                    url_for(
                        "admin_dashboard"
                    )
                )

            return redirect(
                url_for(
                    "dashboard"
                )
            )


        return render_template(
            "login.html",
            error="Invalid email or password."
        )


    return render_template(
        "login.html"
    )


# =========================================================
# LOGOUT
# =========================================================

@app.route(
    "/logout"
)
def logout():

    session.clear()

    flash(
        "You have been logged out.",
        "success"
    )

    return redirect(
        url_for(
            "home"
        )
    )


# =========================================================
# USER DASHBOARD
# =========================================================

@app.route(
    "/dashboard"
)
@login_required
def dashboard():

    return render_template(

        "dashboard.html",

        user_name=session.get(
            "user_name"
        )

    )


# =========================================================
# BATCH DATASET TESTING
# =========================================================

@app.route(
    "/batch_test",
    methods=[
        "GET",
        "POST"
    ]
)
@login_required
def batch_test():

    if request.method == "GET":

        return render_template(
            "batch_test.html"
        )


    uploaded_file = request.files.get(
        "dataset"
    )


    if not uploaded_file:

        return render_template(
            "batch_test.html",
            error="Please select a CSV file."
        )


    original_filename = (
        uploaded_file.filename
        or
        ""
    ).strip()


    if not original_filename:

        return render_template(
            "batch_test.html",
            error="Please select a CSV file."
        )


    safe_filename = secure_filename(
        original_filename
    )


    if not safe_filename.lower().endswith(
        ".csv"
    ):

        return render_template(
            "batch_test.html",
            error="Only CSV files are accepted."
        )


    # =====================================================
    # READ CSV
    # =====================================================

    try:

        dataframe = pd.read_csv(
            uploaded_file
        )

    except UnicodeDecodeError:

        try:

            uploaded_file.stream.seek(
                0
            )

            dataframe = pd.read_csv(
                uploaded_file,
                encoding="latin-1"
            )

        except Exception as error:

            return render_template(
                "batch_test.html",
                error=(
                    "Unable to read CSV file: "
                    +
                    str(
                        error
                    )
                )
            )

    except Exception as error:

        return render_template(
            "batch_test.html",
            error=(
                "Unable to read CSV file: "
                +
                str(
                    error
                )
            )
        )


    if dataframe.empty:

        return render_template(
            "batch_test.html",
            error=(
                "The uploaded CSV file "
                "does not contain any rows."
            )
        )


    dataframe.columns = [

        str(
            column
        ).strip()

        for column in dataframe.columns

    ]


    total_jobs = len(
        dataframe
    )


    if total_jobs > MAX_BATCH_ROWS:

        return render_template(

            "batch_test.html",

            error=(
                f"The uploaded CSV contains "
                f"{total_jobs:,} rows. "
                f"Please use a maximum of "
                f"{MAX_BATCH_ROWS:,} rows "
                f"at one time."
            )

        )


    text_columns = {

        "title",

        "company_profile",

        "description",

        "requirements",

        "benefits"

    }


    available_text_columns = (
        text_columns.intersection(
            dataframe.columns
        )
    )


    if not available_text_columns:

        return render_template(

            "batch_test.html",

            error=(
                "No supported job-text columns were found. "
                "Include at least one of these columns: "
                "title, company_profile, description, "
                "requirements, benefits."
            )

        )


    has_label_column = (
        "fraudulent"
        in
        dataframe.columns
    )


    display_results = []

    download_rows = []

    real_jobs = 0

    fake_jobs = 0

    skipped_jobs = 0

    y_true = []

    y_pred = []


    # =====================================================
    # PROCESS EVERY JOB
    # =====================================================

    for _, row in dataframe.iterrows():

        title = csv_text(
            row.get(
                "title",
                ""
            )
        )

        company_profile = csv_text(
            row.get(
                "company_profile",
                ""
            )
        )

        description = csv_text(
            row.get(
                "description",
                ""
            )
        )

        requirements = csv_text(
            row.get(
                "requirements",
                ""
            )
        )

        benefits = csv_text(
            row.get(
                "benefits",
                ""
            )
        )


        actual_label = None


        if has_label_column:

            raw_label = row.get(
                "fraudulent"
            )

            try:

                if not pd.isna(
                    raw_label
                ):

                    parsed_label = int(
                        float(
                            raw_label
                        )
                    )

                    if parsed_label in (
                        0,
                        1
                    ):

                        actual_label = parsed_label

            except (
                TypeError,
                ValueError
            ):

                actual_label = None


        try:

            result = predict_job(

                title=title,

                company_profile=company_profile,

                description=description,

                requirements=requirements,

                benefits=benefits

            )

        except Exception:

            skipped_jobs += 1

            output_row = row.to_dict()

            output_row[
                "jobsafe_status"
            ] = "SKIPPED"

            output_row[
                "jobsafe_prediction"
            ] = ""

            output_row[
                "jobsafe_fraud_probability"
            ] = ""

            output_row[
                "jobsafe_real_probability"
            ] = ""

            output_row[
                "jobsafe_correct"
            ] = ""

            download_rows.append(
                output_row
            )

            continue


        prediction_label = result[
            "label"
        ]


        predicted_value = (

            1

            if prediction_label == "FAKE JOB"

            else

            0

        )


        if prediction_label == "FAKE JOB":

            fake_jobs += 1

        else:

            real_jobs += 1


        correct = None


        if actual_label in (
            0,
            1
        ):

            correct = (
                predicted_value
                ==
                actual_label
            )

            y_true.append(
                actual_label
            )

            y_pred.append(
                predicted_value
            )


        display_results.append(

            {

                "title": title,

                "prediction": prediction_label,

                "fraud_probability": result[
                    "fraud_probability"
                ],

                "real_probability": result[
                    "real_probability"
                ],

                "actual_label": actual_label,

                "correct": correct

            }

        )


        output_row = row.to_dict()

        output_row[
            "jobsafe_status"
        ] = "TESTED"

        output_row[
            "jobsafe_prediction"
        ] = prediction_label

        output_row[
            "jobsafe_fraud_probability"
        ] = result[
            "fraud_probability"
        ]

        output_row[
            "jobsafe_real_probability"
        ] = result[
            "real_probability"
        ]


        if correct is None:

            output_row[
                "jobsafe_correct"
            ] = ""

        else:

            output_row[
                "jobsafe_correct"
            ] = (
                "YES"
                if correct
                else
                "NO"
            )


        download_rows.append(
            output_row
        )


    # =====================================================
    # BATCH SUMMARY
    # =====================================================

    total_tested = (
        real_jobs
        +
        fake_jobs
    )


    if total_tested > 0:

        real_percentage = round(
            (
                real_jobs
                /
                total_tested
            )
            *
            100,
            2
        )

        fake_percentage = round(
            (
                fake_jobs
                /
                total_tested
            )
            *
            100,
            2
        )

    else:

        real_percentage = 0.0

        fake_percentage = 0.0


    # =====================================================
    # LABELED DATASET EVALUATION
    # =====================================================

    evaluation = None


    if y_true:

        matrix = confusion_matrix(

            y_true,

            y_pred,

            labels=[
                0,
                1
            ]

        )

        tn, fp, fn, tp = matrix.ravel()


        evaluation = {

            "accuracy": round(
                accuracy_score(
                    y_true,
                    y_pred
                )
                *
                100,
                2
            ),

            "precision": round(
                precision_score(
                    y_true,
                    y_pred,
                    zero_division=0
                )
                *
                100,
                2
            ),

            "recall": round(
                recall_score(
                    y_true,
                    y_pred,
                    zero_division=0
                )
                *
                100,
                2
            ),

            "f1": round(
                f1_score(
                    y_true,
                    y_pred,
                    zero_division=0
                )
                *
                100,
                2
            ),

            "tn": int(
                tn
            ),

            "fp": int(
                fp
            ),

            "fn": int(
                fn
            ),

            "tp": int(
                tp
            )

        }


    # =====================================================
    # SAVE COMPLETE RESULT CSV
    # =====================================================

    os.makedirs(
        BATCH_RESULTS_DIR,
        exist_ok=True
    )


    result_file = (

        f"user_"
        f"{session['user_id']}_"
        f"{secrets.token_hex(8)}.csv"

    )


    result_path = os.path.join(
        BATCH_RESULTS_DIR,
        result_file
    )


    output_dataframe = pd.DataFrame(
        download_rows
    )


    output_dataframe.to_csv(

        result_path,

        index=False,

        encoding="utf-8-sig"

    )


    # Browser only shows first 100.
    # Download contains complete results.

    browser_results = display_results[
        :100
    ]


    return render_template(

        "batch_result.html",

        filename=safe_filename,

        result_file=result_file,

        total_jobs=total_jobs,

        total_tested=total_tested,

        real_jobs=real_jobs,

        fake_jobs=fake_jobs,

        skipped_jobs=skipped_jobs,

        real_percentage=real_percentage,

        fake_percentage=fake_percentage,

        evaluation=evaluation,

        results=browser_results,

        displayed_count=len(
            browser_results
        )

    )


# =========================================================
# DOWNLOAD BATCH RESULT CSV
# =========================================================

@app.route(
    "/download_batch_result/<result_file>"
)
@login_required
def download_batch_result(
    result_file
):

    safe_name = secure_filename(
        result_file
    )


    if (
        not safe_name
        or
        safe_name != result_file
    ):

        flash(
            "Invalid batch result file.",
            "danger"
        )

        return redirect(
            url_for(
                "batch_test"
            )
        )


    if session.get(
        "user_role"
    ) != "admin":

        expected_prefix = (
            f"user_"
            f"{session['user_id']}_"
        )

        if not safe_name.startswith(
            expected_prefix
        ):

            flash(
                (
                    "You are not allowed to download "
                    "this batch result."
                ),
                "danger"
            )

            return redirect(
                url_for(
                    "batch_test"
                )
            )


    result_path = os.path.join(
        BATCH_RESULTS_DIR,
        safe_name
    )


    if not os.path.isfile(
        result_path
    ):

        flash(
            "Batch result file not found.",
            "warning"
        )

        return redirect(
            url_for(
                "batch_test"
            )
        )


    return send_file(

        result_path,

        as_attachment=True,

        download_name=safe_name,

        mimetype="text/csv"

    )


# =========================================================
# SINGLE JOB PREDICTION
# =========================================================

@app.route(
    "/predict",
    methods=[
        "GET",
        "POST"
    ]
)
@login_required
def predict():

    if request.method == "POST":

        title = request.form.get(
            "title",
            ""
        )

        company_profile = request.form.get(
            "company_profile",
            ""
        )

        description = request.form.get(
            "description",
            ""
        )

        requirements = request.form.get(
            "requirements",
            ""
        )

        benefits = request.form.get(
            "benefits",
            ""
        )

        linkedin_input = request.form.get(
            "linkedin_url",
            ""
        )


        linkedin_url = normalize_linkedin_url(
            linkedin_input
        )


        if linkedin_url is None:

            return render_template(

                "predict.html",

                error=(
                    "Please enter a valid LinkedIn URL. "
                    "Example: "
                    "https://www.linkedin.com/in/username"
                )

            )


        try:

            result = predict_job(

                title=title,

                company_profile=company_profile,

                description=description,

                requirements=requirements,

                benefits=benefits

            )


            connection = get_db_connection()

            cursor = connection.cursor()


            cursor.execute(
                """
                INSERT INTO predictions
                (
                    user_id,
                    title,
                    company_profile,
                    description,
                    requirements,
                    benefits,
                    linkedin_url,
                    prediction,
                    fraud_probability,
                    real_probability
                )

                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,

                (
                    session[
                        "user_id"
                    ],

                    title,

                    company_profile,

                    description,

                    requirements,

                    benefits,

                    linkedin_url,

                    result[
                        "label"
                    ],

                    result[
                        "fraud_probability"
                    ],

                    result[
                        "real_probability"
                    ]
                )

            )


            prediction_id = cursor.lastrowid

            connection.commit()

            connection.close()


            # =================================================
            # FAKE JOB EMAIL ALERT
            # =================================================

            email_sent = False


            if result[
                "label"
            ] == "FAKE JOB":

                email_sent = send_fake_job_warning_email(

                    recipient_email=session.get(
                        "user_email",
                        ""
                    ),

                    user_name=session.get(
                        "user_name",
                        ""
                    ),

                    job_title=title,

                    fraud_probability=result[
                        "fraud_probability"
                    ]

                )


            return render_template(

                "result.html",

                result=result,

                prediction_id=prediction_id,

                title=title,

                company_profile=company_profile,

                description=description,

                requirements=requirements,

                benefits=benefits,

                linkedin_url=linkedin_url,

                email_sent=email_sent

            )


        except ValueError as error:

            return render_template(
                "predict.html",
                error=str(
                    error
                )
            )


        except Exception as error:

            return render_template(

                "predict.html",

                error=(
                    "Prediction failed: "
                    +
                    str(
                        error
                    )
                )

            )


    return render_template(
        "predict.html"
    )


# =========================================================
# HISTORY
# =========================================================

@app.route(
    "/history"
)
@login_required
def history():

    connection = get_db_connection()

    predictions = connection.execute(
        """
        SELECT *
        FROM predictions

        WHERE user_id = ?

        ORDER BY created_at DESC
        """,
        (
            session[
                "user_id"
            ],
        )
    ).fetchall()

    connection.close()

    return render_template(
        "history.html",
        predictions=predictions
    )


# =========================================================
# DOWNLOAD PDF PREDICTION REPORT
# =========================================================

@app.route(
    "/download_report/<int:prediction_id>"
)
@login_required
def download_report(
    prediction_id
):

    connection = get_db_connection()

    prediction = connection.execute(
        """
        SELECT

            predictions.*,

            users.name AS user_name,

            users.email AS user_email

        FROM predictions

        LEFT JOIN users

        ON predictions.user_id = users.id

        WHERE predictions.id = ?
        """,
        (
            prediction_id,
        )
    ).fetchone()

    connection.close()


    if not prediction:

        flash(
            "Prediction report not found.",
            "warning"
        )

        if session.get(
            "user_role"
        ) == "admin":

            return redirect(
                url_for(
                    "admin_predictions"
                )
            )

        return redirect(
            url_for(
                "history"
            )
        )


    is_admin = (
        session.get(
            "user_role"
        )
        ==
        "admin"
    )


    owns_prediction = (
        prediction[
            "user_id"
        ]
        ==
        session.get(
            "user_id"
        )
    )


    if not is_admin and not owns_prediction:

        flash(
            "You are not allowed to download this report.",
            "danger"
        )

        return redirect(
            url_for(
                "history"
            )
        )


    pdf_buffer = build_prediction_pdf(
        prediction
    )

    filename = (
        f"jobsafe_prediction_{prediction_id}.pdf"
    )


    return send_file(

        pdf_buffer,

        as_attachment=True,

        download_name=filename,

        mimetype="application/pdf"

    )


# =========================================================
# DELETE ONE PREDICTION
# =========================================================

@app.route(
    "/delete_prediction/<int:prediction_id>",
    methods=[
        "POST"
    ]
)
@login_required
def delete_prediction(
    prediction_id
):

    connection = get_db_connection()

    cursor = connection.cursor()

    cursor.execute(
        """
        DELETE FROM predictions

        WHERE id = ?

        AND user_id = ?
        """,
        (
            prediction_id,

            session[
                "user_id"
            ]
        )
    )

    connection.commit()

    connection.close()

    flash(
        "Prediction deleted successfully.",
        "success"
    )

    return redirect(
        url_for(
            "history"
        )
    )


# =========================================================
# DELETE ALL HISTORY
# =========================================================

@app.route(
    "/delete_all_history",
    methods=[
        "POST"
    ]
)
@login_required
def delete_all_history():

    connection = get_db_connection()

    cursor = connection.cursor()

    cursor.execute(
        """
        DELETE FROM predictions

        WHERE user_id = ?
        """,
        (
            session[
                "user_id"
            ],
        )
    )

    connection.commit()

    connection.close()

    flash(
        "All prediction history deleted successfully.",
        "success"
    )

    return redirect(
        url_for(
            "history"
        )
    )


# =========================================================
# ADMIN DASHBOARD
# =========================================================

@app.route(
    "/admin"
)
@admin_required
def admin_dashboard():

    connection = get_db_connection()


    total_users = connection.execute(
        """
        SELECT COUNT(*)
        FROM users
        """
    ).fetchone()[0]


    total_predictions = connection.execute(
        """
        SELECT COUNT(*)
        FROM predictions
        """
    ).fetchone()[0]


    fake_predictions = connection.execute(
        """
        SELECT COUNT(*)
        FROM predictions

        WHERE prediction = 'FAKE JOB'
        """
    ).fetchone()[0]


    real_predictions = connection.execute(
        """
        SELECT COUNT(*)
        FROM predictions

        WHERE prediction = 'REAL JOB'
        """
    ).fetchone()[0]


    connection.close()


    return render_template(

        "admin/admin_dashboard.html",

        total_users=total_users,

        total_predictions=total_predictions,

        fake_predictions=fake_predictions,

        real_predictions=real_predictions

    )


# =========================================================
# ADMIN USERS
# =========================================================

@app.route(
    "/admin/users"
)
@admin_required
def admin_users():

    connection = get_db_connection()


    users = connection.execute(
        """
        SELECT

            id,

            name,

            email,

            role,

            created_at

        FROM users

        ORDER BY created_at DESC
        """
    ).fetchall()


    connection.close()


    return render_template(
        "admin/users.html",
        users=users
    )


# =========================================================
# ADMIN DELETE USER
# =========================================================

@app.route(
    "/admin/users/delete/<int:user_id>",
    methods=[
        "POST"
    ]
)
@admin_required
def admin_delete_user(
    user_id
):

    if user_id == session.get(
        "user_id"
    ):

        flash(
            "You cannot delete your own admin account.",
            "danger"
        )

        return redirect(
            url_for(
                "admin_users"
            )
        )


    connection = get_db_connection()


    try:

        user = connection.execute(
            """
            SELECT

                id,

                name,

                email,

                role

            FROM users

            WHERE id = ?
            """,
            (
                user_id,
            )
        ).fetchone()


        if not user:

            flash(
                "User not found.",
                "warning"
            )

            return redirect(
                url_for(
                    "admin_users"
                )
            )


        if user[
            "role"
        ] == "admin":

            flash(
                "Admin accounts cannot be deleted.",
                "danger"
            )

            return redirect(
                url_for(
                    "admin_users"
                )
            )


        connection.execute(
            """
            DELETE FROM predictions

            WHERE user_id = ?
            """,
            (
                user_id,
            )
        )


        connection.execute(
            """
            DELETE FROM users

            WHERE id = ?

            AND role != 'admin'
            """,
            (
                user_id,
            )
        )


        connection.commit()


        flash(
            (
                f'User "{user["name"]}" '
                f'deleted successfully.'
            ),
            "success"
        )


    except Exception:

        connection.rollback()

        flash(
            "Unable to delete user.",
            "danger"
        )


    finally:

        connection.close()


    return redirect(
        url_for(
            "admin_users"
        )
    )


# =========================================================
# ADMIN PREDICTIONS
# =========================================================

@app.route(
    "/admin/predictions"
)
@admin_required
def admin_predictions():

    connection = get_db_connection()


    predictions = connection.execute(
        """
        SELECT

            predictions.id,

            predictions.title,

            predictions.linkedin_url,

            predictions.prediction,

            predictions.fraud_probability,

            predictions.real_probability,

            predictions.created_at,

            users.name AS user_name,

            users.email AS user_email

        FROM predictions

        LEFT JOIN users

        ON predictions.user_id = users.id

        ORDER BY predictions.created_at DESC
        """
    ).fetchall()


    connection.close()


    return render_template(

        "admin/predictions.html",

        predictions=predictions

    )


# =========================================================
# FILE TOO LARGE
# =========================================================

@app.errorhandler(
    413
)
def file_too_large(
    error
):

    if request.path.startswith(
        "/batch_test"
    ):

        return render_template(

            "batch_test.html",

            error=(
                "The uploaded CSV file is too large. "
                "Please use a CSV file smaller than 50 MB."
            )

        ), 413


    return render_template(
        "errors/500.html"
    ), 413


# =========================================================
# 404 ERROR
# =========================================================

@app.errorhandler(
    404
)
def page_not_found(
    error
):

    return render_template(
        "errors/404.html"
    ), 404


# =========================================================
# 500 ERROR
# =========================================================

@app.errorhandler(
    500
)
def internal_server_error(
    error
):

    return render_template(
        "errors/500.html"
    ), 500


# =========================================================
# START APPLICATION
# =========================================================

if __name__ == "__main__":

    create_database()

    local_ip = get_local_ip()


    print(
        "\n============================================"
    )

    print(
        "Fake Job Detection Web Application Starting..."
    )

    print(
        "============================================"
    )


    print(
        "\nLaptop:"
    )

    print(
        "http://127.0.0.1:5000"
    )


    print(
        "\nAndroid / Other Device:"
    )

    print(
        f"http://{local_ip}:5000"
    )


    print(
        "\nEmail Alert:"
    )


    if EMAIL_ADDRESS and EMAIL_APP_PASSWORD:

        print(
            "Configured"
        )

    else:

        print(
            "Not Configured"
        )


    print(
        "\nBatch Dataset Testing:"
    )

    print(
        "Enabled"
    )


    print(
        "\nIMPORTANT: Laptop and phone must use same Wi-Fi."
    )

    print(
        "============================================\n"
    )


    app.run(

        host="0.0.0.0",

        port=5000,

        debug=False

    )