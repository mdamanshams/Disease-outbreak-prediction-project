"""
preprocess.py
Module 2: Data Preprocessing & Feature Engineering

Cleans text with NLTK, fixes missing/invalid values and removes duplicates and
unlabeled rows. Scaling and TF-IDF are fitted inside train_models.py on the
TRAINING split only, which avoids data leakage into the test set.
"""

import os

import pandas as pd

from utils import DATASET_DIR, NUMERIC_COLS, clean_text

REQUIRED_COLS = ["news_text", "disease_label"] + NUMERIC_COLS


def load_and_preprocess():
    path = os.path.join(DATASET_DIR, "combined_dataset.csv")
    if not os.path.exists(path):
        raise SystemExit("combined_dataset.csv not found. Run `python scraper.py` first.")

    print("[INFO] Loading combined dataset...")
    df = pd.read_csv(path)
    print(f"[INFO] Loaded {len(df)} records")

    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise SystemExit(f"Dataset is missing columns: {missing}")

    # Labels: drop missing / placeholder labels
    df = df.dropna(subset=["disease_label"])
    df["disease_label"] = df["disease_label"].astype(str).str.strip().str.lower()
    df = df[~df["disease_label"].isin(["", "unknown"])]

    # Text and numeric cleanup
    df["news_text"] = df["news_text"].fillna("").astype(str)
    for col in NUMERIC_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[col] = df[col].fillna(df[col].median())

    print("[INFO] Cleaning text with NLTK...")
    df["clean_text"] = df["news_text"].apply(clean_text)

    before = len(df)
    df = df.drop_duplicates(subset=["clean_text"] + NUMERIC_COLS + ["disease_label"])
    print(f"[INFO] Removed {before - len(df)} duplicate rows")

    df = df[["news_text", "clean_text"] + NUMERIC_COLS + ["disease_label"]].reset_index(drop=True)
    print(f"[INFO] Class distribution:\n{df['disease_label'].value_counts().to_string()}")
    return df


if __name__ == "__main__":
    data = load_and_preprocess()
    out = os.path.join(DATASET_DIR, "preprocessed_dataset.csv")
    data.to_csv(out, index=False)
    print(f"\n[DONE] Preprocessing complete -> {out} ({len(data)} rows)")