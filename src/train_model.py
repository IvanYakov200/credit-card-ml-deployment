import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data_loader import TARGET_COLUMN, load_credit_card_dataset


def build_model(model_type: str):
    """
    Создаёт ML pipeline.

    v1: LogisticRegression
    v2: RandomForestClassifier
    """
    if model_type == "logistic_regression":
        return Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        )

    if model_type == "random_forest":
        return Pipeline(
            steps=[
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=200,
                        max_depth=8,
                        min_samples_leaf=10,
                        class_weight="balanced",
                        random_state=42,
                        n_jobs=-1,
                    ),
                )
            ]
        )

    raise ValueError(f"Unknown model_type: {model_type}")


def train_model(data_path: str, model_version: str, model_type: str):
    df = load_credit_card_dataset(data_path)

    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    feature_names = list(X.columns)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42,
    )

    model = build_model(model_type)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    print("\nClassification report:")
    print(classification_report(y_test, y_pred))

    metrics = {
        "model_version": model_version,
        "model_type": model_type,
        "f1_default_class": f1_score(y_test, y_pred, pos_label=1),
        "precision_default_class": precision_score(y_test, y_pred, pos_label=1),
        "recall_default_class": recall_score(y_test, y_pred, pos_label=1),
        "roc_auc": roc_auc_score(y_test, y_proba),
    }

    print("\nMetrics:")
    print(json.dumps(metrics, indent=2))

    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)

    model_path = models_dir / f"model_{model_version}.joblib"
    features_path = models_dir / f"features_{model_version}.json"
    metrics_path = models_dir / f"metrics_{model_version}.json"

    joblib.dump(model, model_path)

    with open(features_path, "w", encoding="utf-8") as f:
        json.dump(feature_names, f, indent=2, ensure_ascii=False)

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print(f"\nSaved model to {model_path}")
    print(f"Saved features to {features_path}")
    print(f"Saved metrics to {metrics_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data-path",
        type=str,
        required=True,
        help="Path to CSV/XLS/XLSX dataset",
    )

    parser.add_argument(
        "--model-version",
        type=str,
        default="v1",
        help="Model version, for example: v1 or v2",
    )

    parser.add_argument(
        "--model-type",
        type=str,
        default="logistic_regression",
        choices=["logistic_regression", "random_forest"],
        help="Type of model to train",
    )

    args = parser.parse_args()

    train_model(
        data_path=args.data_path,
        model_version=args.model_version,
        model_type=args.model_type,
    )