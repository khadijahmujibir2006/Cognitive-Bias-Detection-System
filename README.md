🧠 Cognitive Bias Detection System

Explainable NLP + Psychology-Based AI

📌 Project Overview

The Cognitive Bias Detection System is an intelligent NLP application that analyzes how a person thinks, not just what they feel.
It detects cognitive distortions (thinking biases) in user-written text using a hybrid Machine Learning + Psychology-based approach and provides explainable, human-readable feedback.

This project goes beyond traditional sentiment analysis by identifying thought patterns, their severity, and offering cognitive reframing suggestions.

🎯 Key Objectives

Detect common cognitive biases in natural language text

Provide explainable psychological interpretations

Estimate severity and confidence of detected bias

Suggest healthier cognitive reframing

Build an interactive and user-friendly web interface

🧠 Cognitive Biases Detected

The system currently identifies the following thinking patterns:

Self-Blame

Catastrophizing

Overgeneralization

Black-and-White Thinking

No Bias / Healthy Thought Pattern

🛠️ Technologies Used

Python

Streamlit – Interactive web interface

scikit-learn – Machine Learning model

TF-IDF Vectorizer – Text feature extraction

Logistic Regression – Bias classification

Pandas – Data handling

⚙️ System Architecture

User Input (Natural language thought)

Rule-Based Psychological Analysis

Detects explicit cognitive patterns using predefined linguistic rules

Machine Learning Analysis

Uses TF-IDF + Logistic Regression for pattern classification

Explainable Output

Bias type

Severity level

Confidence score

Psychological explanation

Cognitive reframe suggestion

🖥️ Application Features

📄 Text-based cognitive analysis

🔍 Explainable AI output (not a black box)

⚠️ Severity classification (Low / Medium / High)

📊 Confidence estimation

🧠 Psychological interpretation

🔁 Suggested cognitive reframe

🌐 Interactive Streamlit web app

📸 Sample Input & Output

Input:

This happened because of me, it is my fault


Output:

Detected Bias: Self-Blame

Severity Level: Medium

Confidence Score: 75%

Explanation: Excessive internal attribution of responsibility

Suggested Reframe: Consider situational factors beyond personal control

▶️ How to Run the Project
1️⃣ Clone the Repository
git clone https://github.com/your-username/Cognitive-Bias-Detection-System.git
cd Cognitive-Bias-Detection-System

2️⃣ Install Dependencies
pip install -r requirements.txt

3️⃣ Run the Application
python -m streamlit run src/app.py

4️⃣ Open in Browser
http://localhost:8501

📂 Project Structure
Cognitive-Bias-Detection-System/
│
├── data/
│   └── examples.csv
│
├── src/
│   └── app.py
│
├── requirements.txt
├── README.md
└── .gitignore

⚠️ Disclaimer

This project is intended for educational and research purposes only.
It is not a medical or psychological diagnostic tool.

🏆 Why This Project Is Unique

Combines NLP + Cognitive Psychology

Focuses on thought patterns, not just emotions

Provides explainable and interpretable AI output

Demonstrates real-world mental wellness applications

Ideal for shortlisting, interviews, and academic evaluation

🚀 Future Enhancements

Support for more cognitive distortions

Transformer-based models (BERT)

User history & analytics dashboard

Multilingual bias detection

Online deployment (public access)

👩‍💻 Author

Khadijah Mujibir Rahman
B.E. Computer Science and Engineering
Python | NLP | Machine Learning

⭐ If you like this project, don’t forget to star the repository!

