
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# SILENT SOS - DATA ANALYSIS MODULE
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "data" / "silentsos_combined_raw_dataset.csv"

REPORT_DIR = PROJECT_DIR / "data" / "analysis_reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

print("\n" + "=" * 55)
print("       SILENT SOS - DATA ANALYSIS")
print("=" * 55)

# 1. LOAD DATASET
print("\n[1] Loading dataset...")

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}\n"
        "Please check that the CSV is inside the data folder."
    )

df = pd.read_csv(DATA_PATH, low_memory=False)

print("Dataset loaded successfully!")
print("Total frames:", len(df))
print("Total columns:", len(df.columns))

# 2. CHECK ACTIVITY LABELS
print("\n[2] Activity distribution:")

activity_counts = df["label"].value_counts()

print(activity_counts.to_string())

activity_counts.to_csv(
    REPORT_DIR / "activity_distribution.csv",
    header=["frames"]
)

# 3. POSE DETECTION ANALYSIS
print("\n[3] Pose detection analysis:")

df["pose_detected"] = pd.to_numeric(
    df["pose_detected"], errors="coerce"
)

pose_summary = df.groupby("label").agg(
    total_frames=("pose_detected", "size"),
    detected_frames=("pose_detected", "sum")
)

pose_summary["detection_percentage"] = (
    pose_summary["detected_frames"]
    / pose_summary["total_frames"] * 100
).round(2)

print(pose_summary.to_string())

pose_summary.to_csv(
    REPORT_DIR / "pose_detection_summary.csv"
)

# 4. BODY FEATURE ANALYSIS
print("\n[4] Checking body features:")

body_features = [
    "shoulder_mid_x",
    "shoulder_mid_y",
    "hip_mid_x",
    "hip_mid_y",
    "torso_angle_deg",
    "shoulder_hip_distance",
    "body_bbox_ratio",
    "hip_vertical_velocity",
    "shoulder_vertical_velocity",
    "wrist_nose_distance_left",
    "wrist_nose_distance_right"
]

available_features = [
    col for col in body_features if col in df.columns
]

for col in available_features:
    df[col] = pd.to_numeric(df[col], errors="coerce")

missing_summary = pd.DataFrame({
    "feature": available_features,
    "available_percentage": [
        round(df[col].notna().mean() * 100, 2)
        for col in available_features
    ],
    "missing_values": [
        int(df[col].isna().sum())
        for col in available_features
    ]
})

print(missing_summary.to_string(index=False))

missing_summary.to_csv(
    REPORT_DIR / "feature_missingness.csv",
    index=False
)

# 5. HAND DETECTION ANALYSIS
print("\n[5] Hand detection analysis:")

for col in ["left_hand_detected", "right_hand_detected"]:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        print(
            col,
            ":",
            round(df[col].mean() * 100, 2),
            "% detected"
        )

# 6. CHECK DATA QUALITY
print("\n[6] Dataset quality:")

print("Duplicate rows:", df.duplicated().sum())
print("Missing labels:", df["label"].isna().sum())
print("Missing participant IDs:", df["participant_id"].isna().sum())

# 7. ACTIVITY DISTRIBUTION GRAPH
plt.figure(figsize=(11, 6))

activity_counts.plot(kind="bar")

plt.title("SilentSOS - Activity Distribution")
plt.xlabel("Activity")
plt.ylabel("Number of Frames")
plt.xticks(rotation=35, ha="right")
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "activity_distribution.png",
    dpi=150
)

plt.close()

# 8. POSE DETECTION GRAPH
plt.figure(figsize=(11, 6))

pose_summary["detection_percentage"].plot(kind="bar")

plt.title("SilentSOS - Pose Detection by Activity")
plt.xlabel("Activity")
plt.ylabel("Detection Percentage (%)")
plt.ylim(0, 100)
plt.xticks(rotation=35, ha="right")
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "pose_detection.png",
    dpi=150
)

plt.close()

# 9. FINAL REPORT
print("\n" + "=" * 55)
print("       ANALYSIS COMPLETED SUCCESSFULLY")
print("=" * 55)

print("\nReports saved in:")
print(REPORT_DIR)

print("\nGenerated files:")
print("- activity_distribution.csv")
print("- pose_detection_summary.csv")
print("- feature_missingness.csv")
print("- activity_distribution.png")
print("- pose_detection.png")

print("\nSilentSOS data analysis completed!")
