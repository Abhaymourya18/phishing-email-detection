# 🛡️ Email Phishing Detection System

A Machine Learning-powered web application that detects whether an email is **Phishing** or **Legitimate** using Natural Language Processing (NLP) and multiple machine learning algorithms.

---

## 📌 Overview

Email phishing is one of the most common cybersecurity threats. This project uses machine learning techniques to classify emails as **Phishing** or **Legitimate** based on their textual content.

The application provides real-time predictions along with confidence scores and allows users to compare the performance of multiple machine learning models.

---

## 🚀 Features

- 📧 Detect phishing and legitimate emails
- 🤖 Multiple machine learning models
  - Logistic Regression
  - Random Forest
  - Naive Bayes
  - Support Vector Machine (SVM)
- 📊 Confidence score prediction
- ⚠️ Risk level indication
- 📈 Model comparison and evaluation
- 🎨 Interactive Streamlit interface
- 🧩 Modular project structure

---

## 🛠️ Tech Stack

### Programming Language
- Python

### Frontend
- Streamlit

### Machine Learning
- Scikit-learn
- TF-IDF Vectorization

### Libraries
- Pandas
- NumPy
- Matplotlib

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
├── scripts/
│   └── 9_combined_train.py
│
├── README.md
├── requirements.txt
└── .gitignore
```

---

## ⚙️ Installation

### Clone the repository

```bash
git clone https://github.com/Abhaymourya18/phishing-email-detection.git
cd phishing-email-detection
```

### Install dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Run the Application

```bash
streamlit run app/gui.py
```

---

## 🧠 Generate Trained Models

The training dataset and trained model files are **not included** in this repository because of their large size.

To generate the models:

1. Place the dataset inside the `data/` folder.

Example:

```text
data/
└── final_combined_dataset.csv
```

2. Run the training script:

```bash
python scripts/9_combined_train.py
```

The trained models will be generated automatically inside the `models/` directory.

---

## 🔍 Workflow

1. User enters email content.
2. Text preprocessing and cleaning.
3. TF-IDF vectorization.
4. Selected ML model performs prediction.
5. Confidence score is calculated.
6. Prediction and risk level are displayed.

---

## 📊 Models Used

| Model | Purpose |
|--------|----------|
| Logistic Regression | Linear Classification |
| Random Forest | Ensemble Learning |
| Naive Bayes | Probabilistic Classification |
| Support Vector Machine | Margin-based Classification |

---

## 📈 Future Improvements

- Live email fetching (IMAP)
- Deep Learning models (LSTM/BERT)
- Email attachment analysis
- REST API deployment
- User authentication
- Docker support
- Cloud deployment

---

## 👨‍💻 Author

**Abhay Mourya**

B.Tech Computer Science Engineering

GitHub: https://github.com/Abhaymourya18

---

## ⭐ If you found this project useful, consider giving it a star!