import pandas as pd
import pickle
import os
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from datetime import datetime

def evaluate_models(dataset_path="data/final_combined_dataset.csv", models_folder="models"):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = f"model_performance_matrix_{timestamp}.csv"

    print("🔍 [CHECK 1] Checking dataset path...")
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"❌ Dataset not found at: {dataset_path}")

    print("📄 Reading dataset...")
    df = pd.read_csv(dataset_path, low_memory=False)

    if df.empty:
        raise ValueError("❌ Dataset is empty. Check if preprocessing or combining failed.")

    print("🔍 [CHECK 2] Checking required columns...")
    required_columns = ['clean_text', 'label']
    if not all(col in df.columns for col in required_columns):
        raise KeyError(f"❌ Missing required columns: {required_columns}")

    print("🧹 Cleaning label column...")
    df['label'] = df['label'].astype(str).str.strip().replace({'spam': 1, 'ham': 0, '1.0': 1, '0.0': 0})
    df['label'] = pd.to_numeric(df['label'], errors='coerce')

    print("🧹 Dropping empty or invalid rows...")
    before_clean = len(df)
    df = df.dropna(subset=['clean_text', 'label'])
    df = df[df['clean_text'].str.strip() != '']
    df = df[df['label'].isin([0, 1])]
    after_clean = len(df)

    print(f"✅ Cleaned {before_clean - after_clean} rows. Remaining rows: {after_clean}")
    if df.empty:
        raise ValueError("❌ No valid data left after cleaning.")

    X_text = df['clean_text']
    y = df['label']

    print("🔍 [CHECK 3] Searching for latest vectorizer...")
    vectorizer_path = None
    for root, dirs, files in os.walk(models_folder):
        for file in sorted(files, reverse=True):
            if file.startswith("vectorizer") and file.endswith(".pkl"):
                vectorizer_path = os.path.join(root, file)
                break
        if vectorizer_path:
            break

    if not vectorizer_path:
        raise FileNotFoundError("❌ No vectorizer file found in the models folder.")

    print(f"✅ Found vectorizer: {vectorizer_path}")
    with open(vectorizer_path, 'rb') as f:
        vectorizer = pickle.load(f)

    X = vectorizer.transform(X_text)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print("🧠 Beginning model evaluation...")
    results = []
    model_names = ['naive_bayes', 'logistic_regression', 'random_forest', 'svm']

    for model_name in model_names:
        folder_path = os.path.join(models_folder, model_name)
        if not os.path.exists(folder_path):
            print(f"⚠️ Skipping {model_name}: Folder not found.")
            continue

        files = sorted([f for f in os.listdir(folder_path) if f.endswith('.pkl') and f.startswith(model_name)], reverse=True)
        if not files:
            print(f"⚠️ Skipping {model_name}: No model files found.")
            continue

        model_file = os.path.join(folder_path, files[0])
        print(f"🔍 Evaluating model: {model_name} using file: {model_file}")
        try:
            with open(model_file, 'rb') as f:
                model = pickle.load(f)
            y_pred = model.predict(X_test)

            results.append({
                'Model': model_name,
                'Accuracy': round(accuracy_score(y_test, y_pred), 4),
                'Precision': round(precision_score(y_test, y_pred), 4),
                'Recall': round(recall_score(y_test, y_pred), 4),
                'F1-Score': round(f1_score(y_test, y_pred), 4)
            })
        except Exception as e:
            print(f"❌ Failed to evaluate {model_name}: {e}")

    if not results:
        raise ValueError("❌ No model evaluations completed successfully.")

    results_df = pd.DataFrame(results)
    results_df.to_csv(output_file, index=False)
    print(f"✅ Evaluation done. Results saved to: {output_file}")
    return results_df, output_file
