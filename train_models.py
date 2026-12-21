"""
train_models.py
Module 3: AI Model Training & Evaluation

Trains Random Forest, Decision Tree and a Neural Network on TF-IDF + scaled
climate features. The TF-IDF vectorizer and the scaler are fitted on the
training split only. Saves all models, the fitted transformers, comparison
charts and metrics.json (read by the web app to show real accuracies).
"""

import json
import os
import random

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from scipy.sparse import csr_matrix, hstack
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import Dense, Dropout, Input
from tensorflow.keras.models import Sequential
from tensorflow.keras.utils import to_categorical

from utils import DATASET_DIR, MODEL_DIR, NUMERIC_COLS

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

os.makedirs(MODEL_DIR, exist_ok=True)


def load_preprocessed():
    path = os.path.join(DATASET_DIR, "preprocessed_dataset.csv")
    if not os.path.exists(path):
        raise SystemExit("preprocessed_dataset.csv not found. Run `python preprocess.py` first.")
    df = pd.read_csv(path)
    df["clean_text"] = df["clean_text"].fillna("").astype(str)
    return df


def build_features(train_df, test_df):
    """Fit TF-IDF and scaler on train only, then transform both splits."""
    vectorizer = TfidfVectorizer(max_features=500, ngram_range=(1, 2), min_df=2)
    scaler = StandardScaler()

    tfidf_train = vectorizer.fit_transform(train_df["clean_text"])
    tfidf_test = vectorizer.transform(test_df["clean_text"])
    num_train = scaler.fit_transform(train_df[NUMERIC_COLS].values)
    num_test = scaler.transform(test_df[NUMERIC_COLS].values)

    X_train = hstack([tfidf_train, csr_matrix(num_train)]).tocsr()
    X_test = hstack([tfidf_test, csr_matrix(num_test)]).tocsr()
    return X_train, X_test, vectorizer, scaler


def evaluate_model(name, y_true, y_pred, climate_only_mask):
    result = {
        "model": name,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "recall": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }
    if climate_only_mask.sum() > 0:
        result["accuracy_no_text"] = accuracy_score(
            y_true[climate_only_mask], y_pred[climate_only_mask])
    print(f"\n--- {name} ---")
    for key, value in result.items():
        if key != "model":
            print(f"{key:<18}: {value:.4f}")
    return result


def main():
    df = load_preprocessed()
    print(f"[INFO] Dataset size: {len(df)}")

    le = LabelEncoder()
    y_all = le.fit_transform(df["disease_label"])
    num_classes = len(le.classes_)
    print(f"[INFO] Classes ({num_classes}): {list(le.classes_)}")

    train_df, test_df, y_train, y_test = train_test_split(
        df, y_all, test_size=0.2, random_state=SEED, stratify=y_all)
    X_train, X_test, vectorizer, scaler = build_features(train_df, test_df)
    no_text_mask = (test_df["clean_text"].str.strip() == "").values
    print(f"[INFO] Train: {X_train.shape}, Test: {X_test.shape} "
          f"({no_text_mask.sum()} test rows have no news text)")

    results, preds = [], {}

    # 1. Random Forest
    print("\n[INFO] Training Random Forest...")
    rf = RandomForestClassifier(n_estimators=200, max_depth=20, random_state=SEED, n_jobs=-1)
    rf.fit(X_train, y_train)
    preds["Random Forest"] = rf.predict(X_test)
    results.append(evaluate_model("Random Forest", y_test, preds["Random Forest"], no_text_mask))
    joblib.dump(rf, os.path.join(MODEL_DIR, "random_forest_model.pkl"))

    # 2. Decision Tree
    print("\n[INFO] Training Decision Tree...")
    dt = DecisionTreeClassifier(max_depth=15, random_state=SEED)
    dt.fit(X_train, y_train)
    preds["Decision Tree"] = dt.predict(X_test)
    results.append(evaluate_model("Decision Tree", y_test, preds["Decision Tree"], no_text_mask))
    joblib.dump(dt, os.path.join(MODEL_DIR, "decision_tree_model.pkl"))

    # 3. Neural Network
    print("\n[INFO] Training Neural Network...")
    X_train_dense = X_train.toarray()
    X_test_dense = X_test.toarray()
    y_train_cat = to_categorical(y_train, num_classes)

    nn = Sequential([
        Input(shape=(X_train_dense.shape[1],)),
        Dense(256, activation="relu"),
        Dropout(0.3),
        Dense(128, activation="relu"),
        Dropout(0.3),
        Dense(64, activation="relu"),
        Dense(num_classes, activation="softmax"),
    ])
    nn.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    nn.fit(X_train_dense, y_train_cat, epochs=60, batch_size=32, validation_split=0.1,
           callbacks=[EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True)],
           verbose=0)
    preds["Neural Network"] = np.argmax(nn.predict(X_test_dense, verbose=0), axis=1)
    results.append(evaluate_model("Neural Network", y_test, preds["Neural Network"], no_text_mask))
    nn.save(os.path.join(MODEL_DIR, "neural_network_model.h5"))

    # Save fitted transformers
    joblib.dump(le, os.path.join(MODEL_DIR, "label_encoder.pkl"))
    joblib.dump(vectorizer, os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl"))
    joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))

    # Comparison table + chart
    results_df = pd.DataFrame(results)
    results_df.to_csv(os.path.join(MODEL_DIR, "model_comparison.csv"), index=False)

    fig, ax = plt.subplots(figsize=(10, 6))
    metrics = ["accuracy", "precision", "recall", "f1"]
    x = np.arange(len(results_df))
    width = 0.2
    for i, metric in enumerate(metrics):
        ax.bar(x + i * width, results_df[metric], width, label=metric.capitalize())
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(results_df["model"])
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score")
    ax.set_title("Model Performance Comparison")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(MODEL_DIR, "model_comparison.png"), dpi=150)
    plt.close(fig)

    best_idx = results_df["accuracy"].idxmax()
    best_name = results_df.loc[best_idx, "model"]
    print(f"\n[RESULT] Best model: {best_name} "
          f"({results_df.loc[best_idx, 'accuracy'] * 100:.2f}% accuracy)")

    # metrics.json is read by the web app
    metrics_json = {r["model"]: {k: round(float(v), 4) for k, v in r.items() if k != "model"}
                    for r in results}
    metrics_json["best_model"] = best_name
    with open(os.path.join(MODEL_DIR, "metrics.json"), "w") as fh:
        json.dump(metrics_json, fh, indent=2)

    # Confusion matrix of the best model
    cm = confusion_matrix(y_test, preds[best_name], labels=range(num_classes))
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=le.classes_, yticklabels=le.classes_)
    plt.title(f"Confusion Matrix - {best_name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(os.path.join(MODEL_DIR, "confusion_matrix.png"), dpi=150)
    plt.close()

    print("[DONE] Training complete. Artifacts saved in ./models")


if __name__ == "__main__":
    main()