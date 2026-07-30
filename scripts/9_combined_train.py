import pandas as pd
import os
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report
from datetime import datetime

# ==========================
# Paths and Config
# ==========================
dataset_path = "data/final_combined_dataset.csv"
models_folder = "models"  # Main folder for all models
os.makedirs(models_folder, exist_ok=True)

# Subfolders for models
model_folders = {
    "NaiveBayes": os.path.join(models_folder, "NaiveBayes"),
    "LogisticRegression": os.path.join(models_folder, "LogisticRegression"),
    "RandomForest": os.path.join(models_folder, "RandomForest"),
    "SVM": os.path.join(models_folder, "SVM")
}

# Create subfolders
for folder in model_folders.values():
    os.makedirs(folder, exist_ok=True)

# Add timestamp for unique filenames
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

print("📥 Loading dataset...")
df = pd.read_csv(dataset_path, low_memory=False)

# ==========================
# Data Cleaning
# ==========================
print("🔍 Cleaning and normalizing labels...")

# Normalize labels
df['label'] = df['label'].astype(str).str.strip().str.lower()

# Keep only valid labels
valid_labels = ['ham', 'spam', '0', '1', '0.0', '1.0']
df = df[df['label'].isin(valid_labels)]

# Convert to 0 and 1
label_map = {'ham': 0, 'spam': 1, '0': 0, '1': 1, '0.0': 0, '1.0': 1}
df['label'] = df['label'].map(label_map)

# Drop rows with missing/empty clean_text
df = df.dropna(subset=['clean_text'])
df = df[df['clean_text'].str.strip() != '']

print(f"✅ Cleaned dataset shape: {df.shape}")
print("🔍 Label distribution:\n", df['label'].value_counts())

if df.shape[0] == 0:
    raise ValueError("❌ No valid data after cleaning. Check dataset labels and clean_text.")

# ==========================
# Features and Labels
# ==========================
X_text = df['clean_text']
y = df['label']

# ==========================
# Vectorization
# ==========================
print("\n🔹 Vectorizing text...")
vectorizer = TfidfVectorizer(max_features=5000, min_df=1)
X = vectorizer.fit_transform(X_text)

# Save the vectorizer in each model folder
for name, folder in model_folders.items():
    vec_file = os.path.join(folder, f"vectorizer_{timestamp}.pkl")
    with open(vec_file, 'wb') as f:
        pickle.dump(vectorizer, f)
    print(f"✅ Vectorizer saved at {vec_file}")

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ==========================
# Model Training
# ==========================
models = {
    "NaiveBayes": MultinomialNB(),
    "LogisticRegression": LogisticRegression(max_iter=2000),
    "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42),
    "SVM": LinearSVC(max_iter=2000)
}

print("\n🚀 Training models...")
for name, model in models.items():
    print(f"\n🔹 Training {name}...")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # Evaluate
    acc = accuracy_score(y_test, y_pred)
    print(f"{name} Accuracy: {acc:.4f}")
    print(classification_report(y_test, y_pred))

    # Save model
    model_file = os.path.join(model_folders[name], f"{name}_{timestamp}.pkl")
    with open(model_file, 'wb') as f:
        pickle.dump(model, f)

    print(f"✅ {name} model saved at {model_file}")

print("\n🎯 All models trained and saved successfully!")
