import os
import glob
import pandas as pd

# Input and output folders
input_folder = "p_values"           # folder containing your CSVs
output_folder = "p_value_fdr" # folder to save filtered results
os.makedirs(output_folder, exist_ok=True)

# Loop through all CSV files
for file_path in glob.glob(os.path.join(input_folder, "*.csv")):
    try:
        df = pd.read_csv(file_path)

        if "p_value_fdr" not in df.columns:
            print(f"⚠️ Skipping {file_path} — no 'p_value_fdr' column found.")
            continue

        # Keep only rows with corrected p-value < 0.05
        filtered_df = df[df["p_value_fdr"] < 0.05]

        # Save to output folder
        output_path = os.path.join(output_folder, os.path.basename(file_path))
        filtered_df.to_csv(output_path, index=False)

        print(f"✅ {os.path.basename(file_path)} — kept {len(filtered_df)} rows out of {len(df)}")

    except Exception as e:
        print(f"❌ Error processing {file_path}: {e}")
