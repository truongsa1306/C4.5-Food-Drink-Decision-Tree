"""Stratified holdout, five-fold CV, model comparisons, and real-example output."""

from __future__ import annotations

from pathlib import Path
import re
import time
import numpy as np
import pandas as pd

from .c45 import C45LikeTree, SmallRandomForest
from .data import CLASS_ORDER, FEATURES

MODEL_NAMES = [
    "Majority baseline",
    "ID3-like (information gain)",
    "CART-like (Gini)",
    "C4.5-like (gain ratio)",
    "C4.5-like + reduced-error pruning",
    "Random forest (10 custom CART trees)",
]


def stratified_split_indices(y, test_size: float = 0.2, random_state: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic, dependency-free stratified split."""
    labels = np.asarray(y, dtype=object)
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")
    rng = np.random.default_rng(random_state)
    train_idx, test_idx = [], []
    for label in sorted(np.unique(labels).tolist()):
        ids = np.flatnonzero(labels == label)
        if len(ids) < 2:
            raise ValueError(f"Class {label!r} needs at least two rows for a stratified split")
        ids = rng.permutation(ids)
        n_test = min(len(ids) - 1, max(1, int(round(len(ids) * test_size))))
        test_idx.extend(ids[:n_test].tolist())
        train_idx.extend(ids[n_test:].tolist())
    return np.asarray(sorted(train_idx)), np.asarray(sorted(test_idx))


def stratified_kfold_indices(y, n_splits: int = 5, random_state: int = 42):
    """Yield train/test row indices with every class represented in each fold."""
    labels = np.asarray(y, dtype=object)
    per_fold: list[list[int]] = [[] for _ in range(n_splits)]
    rng = np.random.default_rng(random_state)
    for label in sorted(np.unique(labels).tolist()):
        ids = rng.permutation(np.flatnonzero(labels == label))
        if len(ids) < n_splits:
            raise ValueError(f"Class {label!r} has {len(ids)} rows, fewer than {n_splits} folds")
        for i, part in enumerate(np.array_split(ids, n_splits)):
            per_fold[i].extend(part.tolist())
    all_idx = np.arange(len(labels))
    for i in range(n_splits):
        valid = np.asarray(sorted(per_fold[i]), dtype=int)
        train = np.setdiff1d(all_idx, valid, assume_unique=True)
        yield train, valid


def classification_metrics(y_true, y_pred, labels: list[str] | None = None) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    y_true = np.asarray(y_true, dtype=object)
    y_pred = np.asarray(y_pred, dtype=object)
    labels = labels or sorted(set(y_true.tolist()) | set(y_pred.tolist()))
    matrix = np.zeros((len(labels), len(labels)), dtype=int)
    index = {label: i for i, label in enumerate(labels)}
    for actual, predicted in zip(y_true, y_pred):
        matrix[index[actual], index[predicted]] += 1
    rows = []
    supports = matrix.sum(axis=1)
    f1s, precisions, recalls = [], [], []
    for i, label in enumerate(labels):
        tp = int(matrix[i, i])
        fp = int(matrix[:, i].sum() - tp)
        fn = int(matrix[i, :].sum() - tp)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)
        rows.append({"Class": label, "precision": precision, "recall": recall, "f1": f1, "support": int(supports[i])})
    total = int(supports.sum())
    weighted = lambda values: float(np.average(values, weights=supports)) if total else 0.0
    metrics = {
        "accuracy": float(np.trace(matrix) / total) if total else 0.0,
        "macro_precision": float(np.mean(precisions)) if labels else 0.0,
        "macro_recall": float(np.mean(recalls)) if labels else 0.0,
        "macro_f1": float(np.mean(f1s)) if labels else 0.0,
        "weighted_precision": weighted(precisions),
        "weighted_recall": weighted(recalls),
        "weighted_f1": weighted(f1s),
        "n": total,
    }
    cm = pd.DataFrame(matrix, index=pd.Index(labels, name="actual"), columns=pd.Index(labels, name="predicted"))
    per_class = pd.DataFrame(rows)
    return metrics, cm, per_class


def _new_model(name: str, random_state: int):
    common = {"max_depth": 6, "min_samples_leaf": 5, "random_state": random_state}
    if name == "ID3-like (information gain)":
        return C45LikeTree(criterion="information_gain", **common)
    if name == "CART-like (Gini)":
        return C45LikeTree(criterion="gini", **common)
    if name == "C4.5-like (gain ratio)":
        return C45LikeTree(criterion="gain_ratio", **common)
    if name == "C4.5-like + reduced-error pruning":
        return C45LikeTree(criterion="gain_ratio", **common)
    if name == "Random forest (10 custom CART trees)":
        return SmallRandomForest(n_estimators=10, max_depth=6, min_samples_leaf=5, random_state=random_state)
    return None


def _fit_model(name: str, X: pd.DataFrame, y: np.ndarray, random_state: int):
    if name == "Majority baseline":
        counts = pd.Series(y).value_counts()
        majority = sorted(counts.index.tolist(), key=lambda label: (-int(counts[label]), label))[0]
        return {"kind": "majority", "prediction": majority, "classes": sorted(counts.index.tolist())}, len(y), 0
    model = _new_model(name, random_state)
    if name == "C4.5-like + reduced-error pruning":
        grow_idx, prune_idx = stratified_split_indices(y, test_size=0.2, random_state=random_state)
        model.fit(X.iloc[grow_idx].reset_index(drop=True), y[grow_idx])
        before = model.stats()
        model.reduced_error_prune(X.iloc[prune_idx].reset_index(drop=True), y[prune_idx])
        after = model.stats()
        model.pruning_stats_ = {"before": before, "after": after, "pruning_rows": len(prune_idx)}
        return model, len(grow_idx), len(prune_idx)
    model.fit(X.reset_index(drop=True), y)
    return model, len(y), 0


def _predict(model, name: str, X: pd.DataFrame) -> np.ndarray:
    if name == "Majority baseline":
        return np.repeat(model["prediction"], len(X)).astype(object)
    return model.predict(X)


def _predict_scores(model, name: str, X: pd.DataFrame, labels: list[str]) -> np.ndarray:
    """Return aligned continuous class scores for one-vs-rest ROC-AUC."""
    scores = np.zeros((len(X), len(labels)), dtype=float)
    label_index = {label: i for i, label in enumerate(labels)}
    if name == "Majority baseline":
        scores[:, label_index[model["prediction"]]] = 1.0
        return scores
    raw = model.predict_proba(X)
    for j, label in enumerate(model.classes_):
        if label in label_index:
            scores[:, label_index[label]] = raw[:, j]
    return scores


def binary_roc_curve(y_true, scores, positive_label: str) -> tuple[pd.DataFrame, float]:
    """Build a tie-aware binary ROC table and trapezoidal AUC."""
    actual = np.asarray(y_true, dtype=object) == positive_label
    scores = np.asarray(scores, dtype=float)
    positives = int(actual.sum())
    negatives = int((~actual).sum())
    if positives == 0 or negatives == 0:
        raise ValueError("ROC-AUC requires both positive and negative examples")

    thresholds = np.unique(scores)[::-1]
    rows = [{"threshold": np.inf, "tp": 0, "fp": 0, "tpr": 0.0, "fpr": 0.0}]
    for threshold in thresholds:
        predicted = scores >= threshold
        tp = int(np.sum(predicted & actual))
        fp = int(np.sum(predicted & ~actual))
        rows.append({"threshold": float(threshold), "tp": tp, "fp": fp,
                     "tpr": tp / positives, "fpr": fp / negatives})
    curve = pd.DataFrame(rows)
    curve["previous_fpr"] = curve["fpr"].shift(1).fillna(0.0)
    curve["previous_tpr"] = curve["tpr"].shift(1).fillna(0.0)
    curve["strip_width"] = curve["fpr"] - curve["previous_fpr"]
    curve["strip_area"] = curve["strip_width"] * (curve["tpr"] + curve["previous_tpr"]) / 2.0
    auc = float(curve["strip_area"].sum())
    return curve, auc


def multiclass_roc_auc(y_true, score_matrix, labels: list[str], model: str | None = None,
                       fold: int | None = None) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Compute macro/weighted one-vs-rest ROC-AUC and retain class ROC points."""
    y_true = np.asarray(y_true, dtype=object)
    score_matrix = np.asarray(score_matrix, dtype=float)
    if score_matrix.shape != (len(y_true), len(labels)):
        raise ValueError("Score matrix shape does not match y_true and labels")
    per_class, curves = [], []
    for j, label in enumerate(labels):
        curve, auc = binary_roc_curve(y_true, score_matrix[:, j], label)
        per_class.append({"class": label, "roc_auc_ovr": auc,
                          "support": int(np.sum(y_true == label))})
        curve.insert(0, "class", label)
        if model is not None:
            curve.insert(0, "model", model)
        if fold is not None:
            curve.insert(0, "fold", fold)
        curves.append(curve)
    per_class_df = pd.DataFrame(per_class)
    supports = per_class_df["support"].to_numpy(dtype=float)
    aucs = per_class_df["roc_auc_ovr"].to_numpy(dtype=float)
    metrics = {
        "macro_roc_auc_ovr": float(aucs.mean()),
        "weighted_roc_auc_ovr": float(np.average(aucs, weights=supports)),
    }
    if model is not None:
        per_class_df.insert(0, "model", model)
    if fold is not None:
        per_class_df.insert(0, "fold", fold)
    return metrics, per_class_df, pd.concat(curves, ignore_index=True)


def cross_validate(X: pd.DataFrame, y, n_splits: int = 5, random_state: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run stratified CV using fixed, declared hyperparameters."""
    labels = sorted(np.unique(np.asarray(y, dtype=object)).tolist())
    fold_rows = []
    for fold, (train_idx, valid_idx) in enumerate(stratified_kfold_indices(y, n_splits, random_state), start=1):
        X_train = X.iloc[train_idx].reset_index(drop=True)
        y_train = np.asarray(y, dtype=object)[train_idx]
        X_valid = X.iloc[valid_idx].reset_index(drop=True)
        y_valid = np.asarray(y, dtype=object)[valid_idx]
        for mi, name in enumerate(MODEL_NAMES):
            fit_start = time.perf_counter()
            model, fit_rows, pruning_rows = _fit_model(name, X_train, y_train, random_state + fold * 101 + mi)
            fit_seconds = time.perf_counter() - fit_start
            inference_start = time.perf_counter()
            prediction = _predict(model, name, X_valid)
            score_matrix = _predict_scores(model, name, X_valid, labels)
            inference_seconds = time.perf_counter() - inference_start
            scores, _, _ = classification_metrics(y_valid, prediction, labels)
            roc_scores, roc_per_class, _ = multiclass_roc_auc(y_valid, score_matrix, labels)
            scores.update(roc_scores)
            scores.update({f"roc_auc_ovr_{re.sub(r'[^a-z0-9]+', '_', row['class'].lower()).strip('_')}":
                          float(row["roc_auc_ovr"]) for _, row in roc_per_class.iterrows()})
            fold_rows.append({
                "fold": fold, "model": name, "train_rows": len(train_idx),
                "fit_rows": fit_rows, "pruning_rows": pruning_rows,
                "validation_rows": len(valid_idx), "fit_seconds": fit_seconds,
                "inference_seconds": inference_seconds,
                "fit_predict_seconds": fit_seconds + inference_seconds,
                **scores,
            })
    fold_scores = pd.DataFrame(fold_rows)
    metric_cols = ["accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1",
                   "macro_roc_auc_ovr", "weighted_roc_auc_ovr"]
    metric_cols += [column for column in fold_scores.columns if column.startswith("roc_auc_ovr_")]
    metric_cols += [
                   "fit_seconds", "inference_seconds", "fit_predict_seconds"]
    summary_rows = []
    for name, group in fold_scores.groupby("model", sort=False):
        row = {"model": name}
        for metric in metric_cols:
            row[f"{metric}_mean"] = float(group[metric].mean())
            row[f"{metric}_std"] = float(group[metric].std(ddof=1)) if len(group) > 1 else 0.0
        summary_rows.append(row)
    return fold_scores, pd.DataFrame(summary_rows)


def run_experiment(sample: pd.DataFrame, project_root: str | Path,
                   test_size: float = 0.2, n_splits: int = 5, random_state: int = 42) -> dict:
    project_root = Path(project_root)
    table_dir = project_root / "outputs" / "tables"
    model_dir = project_root / "outputs" / "models"
    table_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    X = sample[FEATURES].astype(float).reset_index(drop=True)
    y = sample["Class"].astype(str).to_numpy(dtype=object)
    if X.isna().any().any() or not np.isfinite(X.to_numpy()).all():
        raise ValueError("Model input has missing or non-finite values")

    # The final test partition is separated before CV and is not used for fitting,
    # pruning, or feature selection.
    development_idx, test_idx = stratified_split_indices(y, test_size=test_size, random_state=random_state)
    X_dev, y_dev = X.iloc[development_idx].reset_index(drop=True), y[development_idx]
    X_test, y_test = X.iloc[test_idx].reset_index(drop=True), y[test_idx]
    split_manifest = pd.DataFrame([
        {"partition": "development", "rows": len(development_idx), "fraction_of_sample": len(development_idx) / len(sample)},
        {"partition": "final_test", "rows": len(test_idx), "fraction_of_sample": len(test_idx) / len(sample)},
    ])
    split_manifest.to_csv(table_dir / "holdout_split.csv", index=False)

    fold_scores, cv_summary = cross_validate(X_dev, y_dev, n_splits=n_splits, random_state=random_state)
    fold_scores.to_csv(table_dir / "cross_validation_folds.csv", index=False)
    cv_summary.to_csv(table_dir / "cross_validation_summary.csv", index=False)

    test_rows, matrices, per_class_rows, fitted, roc_rows, roc_curves = [], {}, [], {}, [], []
    importance_rows = []
    actual_partition = sample.iloc[test_idx][["RecipeId", "Name", "RecipeCategory", "Class"]].reset_index(drop=True).copy()
    for mi, name in enumerate(MODEL_NAMES):
        fit_start = time.perf_counter()
        model, fit_rows, pruning_rows = _fit_model(name, X_dev, y_dev, random_state + 20_000 + mi)
        fit_seconds = time.perf_counter() - fit_start
        inference_start = time.perf_counter()
        predictions = _predict(model, name, X_test)
        score_matrix = _predict_scores(model, name, X_test, CLASS_ORDER)
        inference_seconds = time.perf_counter() - inference_start
        scores, cm, per_class = classification_metrics(y_test, predictions, CLASS_ORDER)
        roc_scores, roc_per_class, roc_curve_rows = multiclass_roc_auc(
            y_test, score_matrix, CLASS_ORDER, model=name
        )
        scores.update(roc_scores)
        roc_per_class.insert(0, "partition", "final_test")
        roc_rows.append(roc_per_class)
        roc_curves.append(roc_curve_rows)
        test_rows.append({"model": name, "fit_rows": fit_rows, "pruning_rows": pruning_rows,
                          "fit_seconds": fit_seconds, "inference_seconds": inference_seconds,
                          "inference_ms_per_recipe": inference_seconds / max(len(X_test), 1) * 1000,
                          **scores})
        matrices[name] = cm
        per_class.insert(0, "model", name)
        per_class_rows.append(per_class)
        actual_partition[f"pred::{name}"] = predictions
        for j, label in enumerate(CLASS_ORDER):
            actual_partition[f"score::{name}::{label}"] = score_matrix[:, j]
        fitted[name] = model
        if hasattr(model, "feature_importances_") and model.feature_importances_ is not None:
            importance_rows.extend({"model": name, "feature": feature, "importance": float(value)}
                                   for feature, value in zip(FEATURES, model.feature_importances_))
    test_metrics = pd.DataFrame(test_rows)
    test_metrics.to_csv(table_dir / "holdout_test_metrics.csv", index=False)
    pd.concat(roc_rows, ignore_index=True).to_csv(table_dir / "holdout_roc_auc_per_class.csv", index=False)
    roc_curve_table = pd.concat(roc_curves, ignore_index=True)
    roc_curve_table.to_csv(table_dir / "holdout_roc_curves.csv", index=False)
    roc_curve_table[["model", "class", "threshold", "tp", "fp", "tpr", "fpr",
                     "previous_tpr", "previous_fpr", "strip_width", "strip_area"]].to_csv(
        table_dir / "roc_auc_trapezoid_details.csv", index=False
    )
    pd.concat(per_class_rows, ignore_index=True).to_csv(table_dir / "holdout_per_class_metrics.csv", index=False)
    for name, matrix in matrices.items():
        slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
        matrix.to_csv(table_dir / f"confusion_{slug}.csv")
    if importance_rows:
        pd.DataFrame(importance_rows).to_csv(table_dir / "feature_importance.csv", index=False)

    actual_partition.to_csv(table_dir / "heldout_predictions.csv", index=False)
    # Select a real held-out Food.com recipe from the first represented class.
    demo_idx = 0
    demo = sample.iloc[test_idx].iloc[[demo_idx]].copy()
    demo["Predicted_C45_like"] = fitted["C4.5-like (gain ratio)"].predict(X_test.iloc[[demo_idx]])[0]
    demo.to_csv(table_dir / "heldout_demo_recipe.csv", index=False)

    return {
        "sample": sample, "X": X, "y": y,
        "X_dev": X_dev, "y_dev": y_dev, "X_test": X_test, "y_test": y_test,
        "development_indices": development_idx, "test_indices": test_idx,
        "fold_scores": fold_scores, "cv_summary": cv_summary,
        "test_metrics": test_metrics, "matrices": matrices, "fitted": fitted,
        "heldout_predictions": actual_partition, "demo": demo,
        "holdout_roc_auc_per_class": pd.concat(roc_rows, ignore_index=True),
        "holdout_roc_curves": roc_curve_table,
    }
