# 🛡️ Email Phishing Detection System

A machine learning-powered web application that detects whether an email is **Phishing** or **Legitimate** using multiple classification algorithms. The application provides predictions along with confidence scores and comparative model performance.

---

## 📌 Overview

Email phishing attacks continue to be one of the most common cybersecurity threats. This project leverages Natural Language Processing (NLP) and Machine Learning to classify email content into phishing or legitimate categories.

The system allows users to enter email text, select a machine learning model, and instantly receive a prediction with the corresponding confidence level.

---

## 🚀 Features

- 🔍 Detects **Phishing** and **Legitimate** emails
- 🤖 Supports multiple ML models
  - Logistic Regression
  - Random Forest
  - Naive Bayes
  - Support Vector Machine (SVM)
- 📊 Displays confidence score and risk level
- 📈 Compare performance of all trained models
- 📥 Export evaluation metrics as CSV
- 🧩 Modular and reusable project structure

---

## 🛠️ Tech Stack

### Frontend
- Streamlit

### Backend
- Python

### Machine Learning
- Scikit-learn
- TF-IDF Vectorization
- Pickle

### Libraries
- pandas
- numpy
- scikit-learn
- streamlit

---

## 📂 Project Structure

```text
phishing_email_detection/
│
├── app/
│   ├── gui.py
│   ├── utils.py
│   └── evaluate_models.py
│
├── models/
│   ├── logistic_regression/
│   ├── random_forest/
│   ├── naive_bayes/
│   └── svm/
│
├── scripts/
│
├── README.md
├── requirements.txt
└── .gitignore
```

> **Note:** The training dataset is intentionally excluded from this repository due to its large size.

---

## ⚙️ Installation

### Clone the repository

```bash
git clone https://github.com/<YOUR_USERNAME>/phishing-email-detection.git
cd phishing-email-detection
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run the application

```bash
streamlit run app/gui.py
```

---

## 🧠 Machine Learning Workflow

1. Email text is entered by the user.
2. Text preprocessing and cleaning.
3. TF-IDF vectorization.
4. Selected ML model performs prediction.
5. Confidence score is calculated.
6. Result is displayed with risk assessment.

---

## 📊 Model Performance

| Model | Accuracy | Precision | Recall | F1 Score |
|--------|:--------:|:---------:|:------:|:--------:|
| Logistic Regression | 95% | 93% | 94% | 94% |
| Random Forest | 96% | 95% | 95% | 95% |
| Naive Bayes | *Add Results* | | | |
| Support Vector Machine | *Add Results* | | | |

---

## 📌 Future Improvements

- Live email fetching using IMAP
- Deep Learning models (LSTM/BERT)
- User authentication
- Database integration
- Email attachment analysis
- REST API deployment

---

## 👨‍💻 Author

**Abhay Mourya**

B.Tech Computer Science Engineering (AI/ML Enthusiast)

GitHub: https://github.com/Abhaymourya18

---

## 📄 License

This project is intended for educational and research purposes.