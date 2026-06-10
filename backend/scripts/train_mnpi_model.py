from __future__ import annotations

import argparse
import csv
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


def _load_csv(path: Path, text_col: str, label_col: str) -> tuple[list[str], list[int]]:
    texts: list[str] = []
    labels: list[int] = []

    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if text_col not in (reader.fieldnames or []):
            raise ValueError(f"Missing text column: {text_col}")
        if label_col not in (reader.fieldnames or []):
            raise ValueError(f"Missing label column: {label_col}")

        for row in reader:
            text = (row.get(text_col) or "").strip()
            label_raw = (row.get(label_col) or "").strip()
            if not text or label_raw == "":
                continue
            labels.append(int(label_raw))
            texts.append(text)

    if not texts:
        raise ValueError("No training rows found. Check CSV content.")

    return texts, labels


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MNPI text classifier from CSV.")
    parser.add_argument("--input", required=True, help="Path to CSV file")
    parser.add_argument("--text-col", default="text", help="CSV column containing document text")
    parser.add_argument("--label-col", default="label", help="CSV column with binary label: 1=MNPI, 0=non-MNPI")
    parser.add_argument("--output", default="storage/mnpi_model.joblib", help="Output model path")
    args = parser.parse_args()

    csv_path = Path(args.input)
    out_path = Path(args.output)

    texts, labels = _load_csv(csv_path, args.text_col, args.label_col)

    x_train, x_test, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels,
    )

    model = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=2,
                    max_features=50000,
                    lowercase=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                ),
            ),
        ]
    )

    model.fit(x_train, y_train)
    preds = model.predict(x_test)

    print("\nEvaluation on holdout set:")
    print(classification_report(y_test, preds, digits=4))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out_path)
    print(f"\nSaved model to: {out_path.resolve()}")


if __name__ == "__main__":
    main()
