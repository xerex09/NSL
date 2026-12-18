"""Linear SVM recognition and temporal-pyramid retrieval for AIDA NSL.

Usage:
    python3 models/linear_svm/pipeline.py
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.svm import LinearSVC

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import (
    DATA_DIR,
    extract_pyramid_features,
    score_predictions,
    write_model_tex,
)

MODEL_DIR = Path(__file__).resolve().parent
SEED = 42
N_FOLDS = 5
SVM_C = 0.1


def build_feature_matrix(frame: pd.DataFrame) -> np.ndarray:
    return np.vstack(
        [extract_pyramid_features(DATA_DIR / path, n_bins=3) for path in frame["path"]]
    ).astype(np.float32)


def predict_retrieval(
    features_train: np.ndarray,
    labels_train: np.ndarray,
    features_query: np.ndarray,
) -> np.ndarray:
    similarities = features_query @ features_train.T
    return labels_train[np.argmax(similarities, axis=1)]


def make_classifier() -> LinearSVC:
    return LinearSVC(
        C=SVM_C,
        class_weight="balanced",
        dual=True,
        max_iter=10000,
        random_state=SEED,
    )


def main() -> dict[str, float]:
    train_t1 = pd.read_csv(DATA_DIR / "train_t1.csv")
    train_t2 = pd.read_csv(DATA_DIR / "train_t2.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")

    print("Extracting 3-bin temporal-pyramid features...")
    features_t1 = build_feature_matrix(train_t1)
    features_t2 = build_feature_matrix(train_t2)
    features_test = build_feature_matrix(test_df)

    rng = np.random.default_rng(SEED)
    order_t1 = rng.permutation(len(train_t1))
    order_t2 = rng.permutation(len(train_t2))
    predictions_t1 = np.empty(len(train_t1), dtype=object)
    predictions_t2 = np.empty(len(train_t2), dtype=object)

    print("Running 5-fold validation...")
    for fold in range(N_FOLDS):
        val_t1 = order_t1[fold::N_FOLDS]
        fit_t1 = np.setdiff1d(order_t1, val_t1, assume_unique=True)
        predictions_t1[val_t1] = predict_retrieval(
            features_t1[fit_t1],
            train_t1["phrase"].to_numpy()[fit_t1],
            features_t1[val_t1],
        )

        val_t2 = order_t2[fold::N_FOLDS]
        fit_t2 = np.setdiff1d(order_t2, val_t2, assume_unique=True)
        classifier = make_classifier()
        classifier.fit(features_t2[fit_t2], train_t2["sign"].to_numpy()[fit_t2])
        predictions_t2[val_t2] = classifier.predict(features_t2[val_t2])

    scores = score_predictions(train_t1, predictions_t1, train_t2, predictions_t2)
    print(
        f"[linear_svm] 5-fold CV -> S_T1={scores['S_T1']:.4f}, "
        f"S_T2={scores['S_T2']:.4f}, S_final={scores['S_final']:.4f}"
    )

    test_predictions = np.empty(len(test_df), dtype=object)
    mask_t1 = test_df["task_type"].eq("translation").to_numpy()
    mask_t2 = test_df["task_type"].eq("recognition").to_numpy()
    if mask_t1.any():
        test_predictions[mask_t1] = predict_retrieval(
            features_t1,
            train_t1["phrase"].to_numpy(),
            features_test[mask_t1],
        )
    if mask_t2.any():
        classifier = make_classifier()
        classifier.fit(features_t2, train_t2["sign"].to_numpy())
        test_predictions[mask_t2] = classifier.predict(features_test[mask_t2])

    submission = pd.DataFrame(
        {
            "sequence_id": test_df["sequence_id"],
            "task_type": test_df["task_type"],
            "prediction": test_predictions,
        }
    )
    submission.to_csv(MODEL_DIR / "submission.csv", index=False)
    write_model_tex(
        MODEL_DIR / "model_info.tex",
        "Class-Balanced Linear SVM",
        "Cosine 1-NN retrieval over 3-bin temporal-pyramid landmark features.",
        f"Class-balanced LinearSVC (C={SVM_C:g}) over 3-bin temporal-pyramid features.",
        scores,
        len(submission),
    )
    print(f"Saved {MODEL_DIR / 'submission.csv'} and {MODEL_DIR / 'model_info.tex'}")
    return scores


if __name__ == "__main__":
    main()
