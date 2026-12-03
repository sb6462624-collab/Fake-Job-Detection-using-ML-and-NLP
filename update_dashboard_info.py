from pathlib import Path

p = Path(r"templates\dashboard.html")

s = p.read_text(encoding="utf-8")

s = s.replace(
    "Dataset Overview",
    "Original EMSCAD Dataset Overview",
    1
)

s = s.replace(
    "Total Jobs",
    "Original EMSCAD Jobs",
    1
)

s = s.replace(
    "Real Jobs",
    "EMSCAD Real Jobs",
    1
)

s = s.replace(
    "Fake Jobs",
    "EMSCAD Fake Jobs",
    1
)

s = s.replace(
    "Logistic Regression",
    "Improved Logistic Regression",
    1
)

heading = """        </h2>"""

note = """
        <p class="text-muted mb-4">
            Original EMSCAD benchmark: 17,880 jobs.
            The active improved model also uses 1,000 additional fake-job training samples.
        </p>
"""

start = s.find("Original EMSCAD Dataset Overview")

if start != -1:
    position = s.find(heading, start)

    if position != -1:
        position += len(heading)
        s = s[:position] + note + s[position:]

p.write_text(s, encoding="utf-8")

print("DASHBOARD DATASET INFORMATION UPDATED SUCCESSFULLY")
