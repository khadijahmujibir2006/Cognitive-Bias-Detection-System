import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from datetime import datetime

# ---------------- SESSION STATE ----------------
if "history" not in st.session_state:
    st.session_state.history = []

# ---------------- LOAD DATA ----------------
df = pd.read_csv("data/examples.csv")

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df["text"])
model = LogisticRegression()
model.fit(X, df["label"])

# ---------------- BIAS KNOWLEDGE BASE ----------------
BIAS_INFO = {
    "Self-Blame": {
        "patterns": ["my fault", "because of me", "it is my fault"],
        "explanation": "Excessively attributing negative outcomes to oneself.",
        "suggestion": "Consider external factors that may have contributed."
    },
    "Catastrophizing": {
        "patterns": ["life is over", "ruined", "worst thing"],
        "explanation": "Assuming the worst possible outcome will occur.",
        "suggestion": "Try evaluating realistic and balanced outcomes."
    },
    "Overgeneralization": {
        "patterns": ["always", "never", "everything"],
        "explanation": "Generalizing a single event to all situations.",
        "suggestion": "Focus on specific situations instead of broad conclusions."
    },
    "Black-and-White Thinking": {
        "patterns": ["either", "all or nothing"],
        "explanation": "Viewing situations in extreme, binary terms.",
        "suggestion": "Try to see situations on a spectrum."
    }
}

def rule_detect(text):
    text = text.lower()
    for bias, info in BIAS_INFO.items():
        if any(p in text for p in info["patterns"]):
            return bias
    return None

def severity_score(text):
    extreme_words = ["always", "never", "ruined", "everything", "completely"]
    count = sum(word in text.lower() for word in extreme_words)
    if count >= 3:
        return "High", 90
    elif count == 2:
        return "Medium", 60
    return "Low", 30

def confidence_score(text):
    length = len(text.split())
    if length >= 12:
        return "90%"
    elif length >= 6:
        return "75%"
    return "60%"

# ---------------- UI ----------------
st.set_page_config(page_title="Cognitive Bias Detection", layout="centered")
st.title("🧠 Cognitive Bias Detection System")

st.write(
    "An **Explainable AI system** that detects cognitive distortions using "
    "a **hybrid Machine Learning + Psychology-based approach**."
)

user_text = st.text_area("Enter your thought:")

if st.button("Analyze"):
    if user_text.strip() == "":
        st.warning("Please enter some text.")
    else:
        rule_bias = rule_detect(user_text)
        severity_label, severity_value = severity_score(user_text)
        confidence = confidence_score(user_text)
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        if rule_bias:
            bias = rule_bias
            method = "Rule-Based Psychology"
            explanation = BIAS_INFO[bias]["explanation"]
            suggestion = BIAS_INFO[bias]["suggestion"]
        else:
            vec = vectorizer.transform([user_text])
            bias = model.predict(vec)[0]
            method = "Machine Learning"
            explanation = "Detected using learned language patterns."
            suggestion = "Reflect on the thought with balanced reasoning."

        # Save to session history
        st.session_state.history.append({
            "Time": timestamp,
            "Text": user_text,
            "Bias": bias,
            "Severity": severity_label,
            "Confidence": confidence
        })

        # ---------------- DISPLAY RESULT ----------------
        st.markdown("## 🔍 Analysis Result")
        st.success(f"**Detected Bias:** {bias}")
        st.markdown(f"**Severity Level:** {severity_label}")
        st.progress(severity_value)
        st.markdown(f"**Confidence Score:** {confidence}")
        st.markdown(f"**Explanation:** {explanation}")
        st.markdown(f"**Suggested Reframe:** {suggestion}")
        st.caption(f"Detection Method: {method}")

# ---------------- SESSION HISTORY ----------------
if st.session_state.history:
    st.markdown("## 📜 Session History")
    history_df = pd.DataFrame(st.session_state.history)
    st.dataframe(history_df)

    # ---------------- ANALYTICS ----------------
    st.markdown("## 📊 Bias Frequency Analytics")
    bias_counts = history_df["Bias"].value_counts()
    st.bar_chart(bias_counts)

    # ---------------- EXPORT ----------------
    csv = history_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download Analysis Report (CSV)",
        data=csv,
        file_name="cognitive_bias_analysis.csv",
        mime="text/csv"
    )
