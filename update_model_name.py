from pathlib import Path

p = Path(r"templates\dashboard.html")

lines = p.read_text(encoding="utf-8").splitlines()

for i, line in enumerate(lines):

    if line.strip() == "Logistic Regression":
        lines[i] = line.replace(
            "Logistic Regression",
            "Improved Logistic Regression"
        )

    if "Logistic Regression is selected because it achieves" in line:
        lines[i] = line.replace(
            "Logistic Regression is selected because it achieves",
            "Improved Logistic Regression is selected because it achieves"
        )

p.write_text("\n".join(lines) + "\n", encoding="utf-8")

print("MODEL NAME UPDATED SUCCESSFULLY")
