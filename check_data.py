import pandas as pd
import os

try:
    print("✅ Script started...")
    print("Current directory:", os.getcwd())
    print("Files in directory:", os.listdir())

    df = pd.read_csv("training_data.csv")

    print("Shape:", df.shape)
    print("Columns:", df.columns.tolist())
    print("\nSample data:\n", df.head())

except Exception as e:
    print("❌ ERROR:", str(e))
