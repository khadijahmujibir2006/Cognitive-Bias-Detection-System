import os
import pandas as pd
from datetime import datetime
from collections import defaultdict
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# ---------------- PATH SETUP ----------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "examples.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
LOG_FILE = os.path.join(OUTPUT_DIR, "results.log")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------------- LOAD DATA ----------------
df = pd.read_csv(DATA_PATH)
X = df["text"]
y = df["label"]

# ---------------- TRAIN ML MODEL ----------------
vectorizer = TfidfVectorizer()
X_vec = vectorizer.fit_transform(X)

model = LogisticRegression()
model.fit(X_vec, y)

# ---------------- RULE BASED ----------------
RULES = {
    "Catastrophizing": ["life is over", "ruined my life"],
    "Overgeneralization": ["always", "never", "everything"],
    "Self-Blame": ["my fault", "because of me"],
    "Black-and-White Thinking": ["either", "all or nothing"]
}

def rule_detect(text):
    text = text.lower()
    detected = []
    for bias, patterns in RULES.items():
        if any(p in text for p in patterns):
            detected.append(bias)
    return detected

# ---------------- LOG ----------------
def log(text, bias):
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(f"{datetime.now()} | {bias} | {text}\n")

# ---------------- MAIN ----------------
print("\n🧠 Cognitive Bias Detection System (Hybrid ML + Rules)")
print("Type 'exit' to quit\n")

while True:
    text = input("Enter text: ")
    if text.lower() == "exit":
        break

    # ML prediction
    vec = vectorizer.transform([text])
    ml_pred = model.predict(vec)[0]

    # Rule detection
    rule_preds = rule_detect(text)

    print("\n🔍 Analysis Result")
    print("ML Prediction:", ml_pred)

    if rule_preds:
        print("Rule-Based Biases:", ", ".join(rule_preds))
        for b in rule_preds:
            log(text, b)
    else:
        print("Rule-Based Biases: None")

    print("-" * 60)
