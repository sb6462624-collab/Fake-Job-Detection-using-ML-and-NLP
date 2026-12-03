from pathlib import Path

p = Path(r"templates\index.html")
s = p.read_text(encoding="utf-8")

s = s.replace(
    "Logistic Regression performance on the Fake Job Detection dataset.",
    "Improved Logistic Regression performance on the Fake Job Detection dataset."
)

s = s.replace(
    "Logistic Regression was selected because it provides strong fake-job recall and balanced overall performance.",
    "Improved Logistic Regression was selected because it provides strong fake-job recall and balanced overall performance."
)

p.write_text(s, encoding="utf-8")

print("HOME PAGE MODEL NAME UPDATED SUCCESSFULLY")
