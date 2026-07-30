import pandas as pd
import os

# Paths
main_combined = "combined_dataset.csv"  # Old combined dataset
folder_path = r"C:\Users\Prateek\OneDrive\Desktop\CODING JOURNEY\EMAIL DETECTOR\7 RAW DATASET"

# Load the old combined dataset
df_main = pd.read_csv(main_combined)

# Merge with new 7 cleaned datasets
for i in range(1, 8):
    file_path = os.path.join(folder_path, f"R{i}_cleaned.csv")
    if os.path.exists(file_path):
        print(f"✅ Adding {file_path}")
        df_new = pd.read_csv(file_path)
        df_main = pd.concat([df_main, df_new], ignore_index=True)
    else:
        print(f"❌ File {file_path} not found!")

# Remove duplicates
df_main.drop_duplicates(subset=['clean_text'], inplace=True)

# Save final merged dataset
df_main.to_csv("final_combined_dataset.csv", index=False)
print(f"\n🎯 Final dataset created with {len(df_main)} records -> saved as final_combined_dataset.csv")
