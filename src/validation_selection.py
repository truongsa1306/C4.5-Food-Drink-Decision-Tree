"""Choose C4.5 settings on a separate validation set; evaluate after selection."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import pickle
import time
from datetime import datetime, timezone
import numpy as np
import pandas as pd

from .c45_original import C45Tree
from .data import FEATURES, CLASS_ORDER
from .experiment import stratified_split_indices, classification_metrics, multiclass_roc_auc
from .visualization import confusion_matrix_svg, tree_svg, roc_curve_svg

DEFAULT_CONFIGS = [{"max_depth": depth, "min_samples_leaf": leaf}
                   for depth in [4, 6, 8, None] for leaf in [2, 5, 10]]


def make_partitions(y, seed=42):
    """Original 80/20 dev/test split; dev -> fitting/selection -> grow/prune."""
    dev, test = stratified_split_indices(y, .2, seed)
    labels = np.asarray(y, dtype=object)
    fitting, selection = stratified_split_indices(labels[dev], .25, seed + 1)
    grow, prune = stratified_split_indices(labels[dev[fitting]], .2, seed + 2)
    return {"grow": dev[fitting[grow]], "prune": dev[fitting[prune]],
            "validation": dev[selection], "test": test, "development": dev}


def select_configuration(X_grow, y_grow, X_prune, y_prune, X_validation, y_validation, configs=None):
    """No test arguments: rank by validation macro-F1, then fewer nodes, then grid order.

    The pruning partition is separate from the configuration-selection partition.
    All candidates see identical partitions. This is holdout validation, not CV.
    """
    configurations = DEFAULT_CONFIGS if configs is None else configs
    if not configurations:
        raise ValueError("At least one configuration is required")
    labels = sorted(set(y_grow))
    rows = []
    for i, config in enumerate(configurations):
        start = time.perf_counter()
        model = C45Tree(**config).fit(X_grow, y_grow)
        grow_seconds = time.perf_counter() - start
        before = model.stats()
        start = time.perf_counter()
        model.reduced_error_prune(X_prune, y_prune)
        prune_seconds = time.perf_counter() - start
        start = time.perf_counter()
        pred = model.predict(X_validation)
        predict_seconds = time.perf_counter() - start
        scores, _, _ = classification_metrics(y_validation, pred, labels)
        rows.append({"config_id": i, "max_depth": config["max_depth"] if config["max_depth"] is not None else "unlimited",
            "min_samples_leaf": config["min_samples_leaf"],
            **{"validation_" + k: v for k, v in scores.items()},
            "nodes_before": before["nodes"], **model.stats(), "grow_seconds": grow_seconds,
            "prune_seconds": prune_seconds, "inference_seconds": predict_seconds})
    table = pd.DataFrame(rows).sort_values(["validation_macro_f1", "nodes", "config_id"],
        ascending=[False, True, True], kind="stable").reset_index(drop=True)
    table.insert(0, "rank", np.arange(1, len(table) + 1))
    winner = int(table.iloc[0]["config_id"])
    table["selected"] = table.config_id.eq(winner)
    return table, dict(configurations[winner])


def metric_substitution(matrix):
    """Keep the exact counts used in every class's precision, recall, F1."""
    rows = []
    for label in matrix.index:
        tp = int(matrix.loc[label, label])
        fp = int(matrix[label].sum() - tp)
        fn = int(matrix.loc[label].sum() - tp)
        tn = int(matrix.to_numpy().sum() - tp - fp - fn)
        rows.append({"class": label, "TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "precision": tp / (tp + fp) if tp + fp else 0.,
            "recall": tp / (tp + fn) if tp + fn else 0.,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.})
    return pd.DataFrame(rows)


def run_validation_selection(root, seed=42, configs=None):
    root = Path(root)
    source = root / "data/processed/food_model_sample.csv"
    sample = pd.read_csv(source)
    if sample.RecipeId.duplicated().any():
        raise ValueError("Duplicate RecipeId would leak across partitions")
    X, y = sample[FEATURES], sample.Class.to_numpy(dtype=object)
    partitions = make_partitions(y, seed)
    output = root / "outputs/validation_selection"
    (output / "models").mkdir(parents=True, exist_ok=True)
    (output / "figures").mkdir(exist_ok=True)
    roles = np.repeat("", len(sample)).astype(object)
    for role in ["grow", "prune", "validation", "test"]:
        roles[partitions[role]] = role
    manifest = sample[["RecipeId", "Class"]].copy()
    manifest["selection_role"] = roles
    manifest.to_csv(output / "partitions.csv", index=False)
    a, b, c = [partitions[k] for k in ["grow", "prune", "validation"]]
    table, winner = select_configuration(X.iloc[a], y[a], X.iloc[b], y[b], X.iloc[c], y[c], configs)
    table.to_csv(output / "validation_grid.csv", index=False)
    # Persist the locked decision before reading test outcomes.
    decision = {"parameters": winner, "selection_metric": "validation macro-F1",
        "tie_break": "fewer post-pruning nodes, then original grid order", "seed": seed,
        "selected_validation_macro_f1": float(table.iloc[0].validation_macro_f1),
        "selection_partitions": {k: len(v) for k, v in partitions.items()},
        "sample_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "algorithm": "C4.5 R8 tree induction + reduced-error pruning",
        "test_usage": "Excluded from this search. Same historical holdout used in earlier project results; not a new independent test.",
        "pruning_criterion": "number of errors, not macro-F1", "selected_utc": datetime.now(timezone.utc).isoformat()}
    (output / "selection.json").write_text(json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8")
    dev, test = partitions["development"], partitions["test"]
    grow, prune = stratified_split_indices(y[dev], .2, seed + 3)
    grow, prune = dev[grow], dev[prune]
    manifest["final_role"] = "test"
    manifest.loc[grow, "final_role"] = "grow"
    manifest.loc[prune, "final_role"] = "prune"
    manifest.to_csv(output / "partitions.csv", index=False)
    start = time.perf_counter()
    unpruned = C45Tree(**winner).fit(X.iloc[grow], y[grow])
    grow_seconds = time.perf_counter() - start
    selected = copy.deepcopy(unpruned)
    start = time.perf_counter()
    selected.reduced_error_prune(X.iloc[prune], y[prune])
    prune_seconds = time.perf_counter() - start
    models = {"selected_unpruned": unpruned, "selected_pruned": selected}
    timings = {"selected_unpruned": grow_seconds, "selected_pruned": grow_seconds + prune_seconds}
    # Fixed pre-declared reference, fitted on exactly the same final grow/prune rows.
    start = time.perf_counter()
    baseline = C45Tree(max_depth=6, min_samples_leaf=5).fit(X.iloc[grow], y[grow])
    baseline.reduced_error_prune(X.iloc[prune], y[prune])
    models["fixed_6_5_pruned"] = baseline
    timings["fixed_6_5_pruned"] = time.perf_counter() - start
    metrics, all_curves, all_auc = [], [], []
    predictions = sample.iloc[test][["RecipeId", "Name", "Class"]].copy()
    for name, model in models.items():
        start = time.perf_counter()
        pred = model.predict(X.iloc[test])
        inference_seconds = time.perf_counter() - start
        values, matrix, per_class = classification_metrics(y[test], pred, CLASS_ORDER)
        scores = model.predict_proba(X.iloc[test])[:, [model.classes_.index(label) for label in CLASS_ORDER]]
        auc, class_auc, curves = multiclass_roc_auc(y[test], scores, CLASS_ORDER, model=name)
        metrics.append({"model": name, **values, **auc, **model.stats(), "fit_rows": len(grow),
            "pruning_rows": 0 if name == "selected_unpruned" else len(prune),
            "training_seconds": timings[name], "inference_seconds": inference_seconds})
        predictions["pred::" + name] = pred
        for j, label in enumerate(CLASS_ORDER):
            predictions[f"score::{name}::{label}"] = scores[:, j]
        matrix.to_csv(output / f"confusion_{name}.csv")
        per_class.to_csv(output / f"per_class_{name}.csv", index=False)
        metric_substitution(matrix).to_csv(output / f"metric_counts_{name}.csv", index=False)
        pd.DataFrame(model.rules()).to_csv(output / f"rules_{name}.csv", index=False)
        with (output / "models" / f"{name}.pkl").open("wb") as stream:
            pickle.dump(model, stream)
        confusion_matrix_svg(matrix, output / "figures" / f"confusion_{name}.svg", name + " - fixed holdout")
        all_curves.append(curves)
        all_auc.append(class_auc)
    metrics = pd.DataFrame(metrics)
    metrics.to_csv(output / "test_metrics.csv", index=False)
    predictions.to_csv(output / "heldout_predictions.csv", index=False)
    curves, auc = pd.concat(all_curves, ignore_index=True), pd.concat(all_auc, ignore_index=True)
    curves.to_csv(output / "roc_thresholds_and_areas.csv", index=False)
    auc.to_csv(output / "roc_auc_per_class.csv", index=False)
    roc_curve_svg(curves, auc, output / "figures/roc_selected.svg", selected_model="selected_pruned")
    tree_svg(selected, output / "figures/tree_selected.svg", "C4.5 R8 induction + REP; validation-selected settings")
    pd.DataFrame(selected.pruning_log_).to_csv(output / "pruning_decisions.csv", index=False)
    decision["final_partitions"] = {"grow": len(grow), "prune": len(prune), "test": len(test)}
    decision["pruning_stats"] = selected.pruning_stats_
    decision["completed_utc"] = datetime.now(timezone.utc).isoformat()
    (output / "selection.json").write_text(json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"grid": table, "decision": decision, "test_metrics": metrics, "models": models,
            "partitions": manifest, "output": output}


if __name__ == "__main__":
    result = run_validation_selection(Path(__file__).resolve().parents[1])
    print(result["grid"].to_string(index=False))
    print("Selected:", result["decision"]["parameters"])
    print(result["test_metrics"].to_string(index=False))
