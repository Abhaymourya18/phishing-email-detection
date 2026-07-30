import streamlit as st
from utils import clean_text, get_risk_level
import os
import pickle
import numpy as np
import pandas as pd
from evaluate import evaluate_models
# All model options and folder names
model_options = {
    "Logistic Regression": "logistic_regression",
    "Random Forest": "random_forest",
    "Naive Bayes": "naive_bayes",
    "SVM": "svm"
}

def get_latest_model_files(folder_path):
    model_file = None
    vectorizer_file = None

    for fname in os.listdir(folder_path):
        if "vectorizer" in fname and fname.endswith(".pkl"):
            vectorizer_file = fname
        elif fname.endswith(".pkl"):
            model_file = fname

    if not model_file or not vectorizer_file:
        raise FileNotFoundError("Model or vectorizer file not found in: " + folder_path)

    return os.path.join(folder_path, model_file), os.path.join(folder_path, vectorizer_file)

st.set_page_config(page_title="Phishing Detector", layout="centered")
st.title(" Email Phishing Detector")

# Input fields
subject = st.text_input(" Subject:")
body = st.text_area(" Body:")
#model selector dropdown 
selected_model_name = st.selectbox(
    "Choose a model for predicition:", list(model_options.keys())
)
model_folder = model_options[selected_model_name]


if st.button("Classify Email"):
    full_text = subject + " " + body
    cleaned_text = clean_text(full_text)

    # Load model and vectorizer dynamically
    folder_path = os.path.join("models", model_folder)
    model_path, vectorizer_path = get_latest_model_files(folder_path)

    with open(model_path, "rb") as f:
        model = pickle.load(f)

    with open(vectorizer_path, "rb") as f:
        vectorizer = pickle.load(f)

    
    # Vectorize & predict
    features = vectorizer.transform([cleaned_text])
    prediction = model.predict(features)[0]
    
    if hasattr(model, "predict_proba"):
        confidence = np.max(model.predict_proba(features)) * 100
    else:
        confidence = 100.0
    

    
    risk_level, color = get_risk_level(prediction, confidence)
    if prediction == 1:
        st.error(f" This email is likely **Phishing**")
    else:
        st.success(f" This email is **Legitimate**")
    
if st.button("Complete Analysis"):
    full_text = subject + " " + body
    if full_text.strip() == "":
        st.warning("Please enter both subject and body to classify.")
    else:
        cleaned_text = clean_text(full_text)
        results = []

        for model_name, folder in model_options.items():
            
            folder_path = os.path.join("models", folder)
            model_path, vectorizer_path = get_latest_model_files(folder_path)

            # Load model and vectorizer
            with open(model_path, "rb") as f:
                model = pickle.load(f)

            with open(vectorizer_path, "rb") as f:
                vectorizer = pickle.load(f)

            # Predict
            features = vectorizer.transform([cleaned_text])
            prediction = model.predict(features)[0]

            # Confidence calculation
            if hasattr(model, "predict_proba"):
                confidence = np.max(model.predict_proba(features)) * 100
            else:
                confidence = 100.0

            # Get Risk Level
            risk_level, color = get_risk_level(prediction, confidence)

            # Store in results
            results.append({
                "Model": model_name,
                "Prediction": "Phishing" if prediction == 1 else "Legitimate",
                "Confidence (%)": round(confidence, 2),
                "Risk Level": risk_level.title()
            })

        # Convert to DataFrame
        df = pd.DataFrame(results)

        # Display table
        st.subheader(" Model Comparison Table")
        st.dataframe(df, use_container_width=True)

        # Optional: bar meter for each model
        st.subheader(" Confidence Level Bars")
        for row in results:
            st.markdown(f"**{row['Model']}** — {row['Risk Level']} ({row['Confidence (%)']}%)")
            bar_color = "green" if row['Confidence (%)'] >= 70 else ("orange" if row['Confidence (%)'] >= 40 else "red")

            st.markdown(f"""
            <div style="background-color: lightgray; border-radius: 10px; height: 20px; width: 100%;">
              <div style="background-color: {bar_color}; width: {row['Confidence (%)']}%; height: 100%; border-radius: 10px; text-align: center; color: white; font-weight: bold;">
                {row['Confidence (%)']}%
              </div>
            </div>
            """, unsafe_allow_html=True)
            
            
    st.markdown("###  *Final Decision*")

    if prediction>=1:
            st.error(" *This Email is PHISHING/SPAM! Be Careful!*")
    else:
            st.success(" *This Email is LEGITIMATE. You can trust it.*")
st.subheader(" Evaluate Model Performance on Full Dataset")

if st.button("Show Model Metrics"):
    try:
        csv_path = "models/model_performance_matrix_20250726_011754.csv"
        df_metrics = pd.read_csv(csv_path)
        st.success(" Evaluation loaded!")
        st.dataframe(df_metrics)

        with open(csv_path, 'rb') as f:
            st.download_button(" Download CSV", f, file_name=os.path.basename(csv_path), mime="text/csv")

    except Exception as e:
        st.error(f"Error loading evaluation CSV: {e}")
