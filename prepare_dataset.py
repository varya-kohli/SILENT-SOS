
from pathlib import Path
import pandas as pd

# ==========================================
# SILENTSOS - COMPLETE DATASET PREPARATION
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"

OLD_DATASET = DATA_DIR / "silentsos_combined_raw_dataset.csv"

OUTPUT_DIR = DATA_DIR / "prepared"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "silentsos_prepared_dataset.csv"


def load_csv(path):
    df = pd.read_csv(path, low_memory=False)
    df.columns = df.columns.str.strip()

    if "label" not in df.columns:
        print(f"SKIPPED: No label column in {path.name}")
        return None

    df["label"] = df["label"].astype("string").str.strip()
    return df


def get_filename(value):
    return str(value).replace("\\", "/").split("/")[-1]


def main():

    if not OLD_DATASET.exists():
        raise FileNotFoundError(
            f"Original dataset not found: {OLD_DATASET}"
        )

    print("\nLoading original combined dataset...")

    old_df = load_csv(OLD_DATASET)

    if old_df is None:
        raise ValueError("Original dataset has no valid label column.")

    # Find sessions already represented in the old dataset.
    old_sessions = set()

    if "source_file" in old_df.columns:
        old_sessions = {
            get_filename(x)
            for x in old_df["source_file"].dropna().unique()
        }

    datasets = [old_df]
    dataset_names = [OLD_DATASET.name]

    # Discover all individual recordings directly inside data/.
    recording_files = sorted(
        DATA_DIR.glob("silentsos_dataset*.csv")
    )

    print("\nChecking individual recordings...")

    for path in recording_files:

        if path.name in old_sessions:
            print(f"ALREADY IN ORIGINAL: {path.name}")
            continue

        df = load_csv(path)

        if df is None:
            continue

        df["recording_session"] = path.name

        datasets.append(df)
        dataset_names.append(path.name)

        print(f"INCLUDED: {path.name} ({len(df)} frames)")

    # Preserve session information for the original dataset.
    if "source_file" in old_df.columns:
        old_df["recording_session"] = (
            old_df["source_file"]
            .fillna("original_unknown_session")
            .astype(str)
        )
    else:
        old_df["recording_session"] = "original_unknown_session"

    # Find columns shared by every source.
    shared_columns = sorted(
        set.intersection(
            *(set(df.columns) for df in datasets)
        )
    )

    if not shared_columns:
        raise ValueError("No common columns found.")

    # Remove exact duplicate rows across different source files.
    # Repeated rows within one recording are preserved.
    seen_hashes = set()
    cleaned_datasets = []
    duplicate_count = 0

    for df, name in zip(datasets, dataset_names):

        hashes = pd.util.hash_pandas_object(
            df[shared_columns].astype("string"),
            index=False
        )

        duplicate_mask = hashes.isin(seen_hashes)

        duplicate_count += int(duplicate_mask.sum())

        cleaned = df.loc[~duplicate_mask].copy()
        cleaned_datasets.append(cleaned)

        seen_hashes.update(hashes.tolist())

        print(
            f"\n{name}: "
            f"{len(cleaned)} retained, "
            f"{int(duplicate_mask.sum())} cross-file duplicates removed"
        )

    combined = pd.concat(
        cleaned_datasets,
        ignore_index=True,
        sort=False
    )

    # Remove rows without a valid activity label.
    before = len(combined)

    combined = combined[
        combined["label"].notna()
        & combined["label"].ne("")
    ].copy()

    invalid_labels = before - len(combined)

    # ======================================
    # SAVE REPORTS
    # ======================================

    activity_counts = combined["label"].value_counts()

    activity_counts.to_csv(
        OUTPUT_DIR / "activity_distribution.csv",
        header=["frames"]
    )

    missing_report = pd.DataFrame({
        "column": combined.columns,
        "missing_values": combined.isna().sum().values,
        "missing_percentage": (
            combined.isna().mean().values * 100
        ).round(2)
    })

    missing_report.to_csv(
        OUTPUT_DIR / "missing_values_report.csv",
        index=False
    )

    combined.to_csv(OUTPUT_FILE, index=False)

    # Record which files were included.
    pd.DataFrame({
        "dataset": dataset_names
    }).to_csv(
        OUTPUT_DIR / "source_manifest.csv",
        index=False
    )

    # ======================================
    # FINAL SUMMARY
    # ======================================

    print("\n====================================")
    print("SILENTSOS DATA PREPARATION COMPLETE")
    print("====================================")

    print("Total frames:", len(combined))
    print("Total columns:", len(combined.columns))
    print("Unique activities:", combined["label"].nunique())
    print("Recording sessions:", combined["recording_session"].nunique())
    print("Cross-file duplicates removed:", duplicate_count)
    print("Invalid labels removed:", invalid_labels)

    print("\nACTIVITY DISTRIBUTION:")
    print(activity_counts.to_string())

    print("\nOUTPUT:")
    print(OUTPUT_FILE)


if __name__ == "__main__":
    main()
