
from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "data" / "silentsos_combined_raw_dataset.csv"

df = pd.read_csv(DATA_PATH, low_memory=False)

landmarks = {
    "Left Shoulder (11)": "pose_11_visibility",
    "Right Shoulder (12)": "pose_12_visibility",
    "Left Hip (23)": "pose_23_visibility",
    "Right Hip (24)": "pose_24_visibility"
}

print("\n========== SILENT SOS LANDMARK DIAGNOSIS ==========\n")

for name, column in landmarks.items():
    if column not in df.columns:
        print(f"{name}: COLUMN NOT FOUND")
        continue

    values = pd.to_numeric(df[column], errors="coerce")
    valid = values.notna()

    passed = (values >= 0.35) & valid

    print(name)
    print("  Values available:", round(valid.mean() * 100, 2), "%")
    print("  Passing threshold:", round(passed.mean() * 100, 2), "%")
    print("  Below threshold:", int((valid & (values < 0.35)).sum()))
    print()

print("========== BY ACTIVITY ==========\n")

for name, column in landmarks.items():
    if column not in df.columns:
        continue

    values = pd.to_numeric(df[column], errors="coerce")

    print(f"\n{name}")
    result = df.assign(_visibility=values).groupby("label")["_visibility"].apply(
        lambda x: round((x >= 0.35).mean() * 100, 2)
    )
    print(result.to_string())

print("\nLandmark diagnosis completed!")
