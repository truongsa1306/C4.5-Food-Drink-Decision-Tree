"""Paired, repeated-CV pruning study; inner validation selects settings, test never selects."""
from __future__ import annotations
import copy
import hashlib
import json
import math
import pickle
import time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from .c45_original import C45Tree
from .data import FEATURES, CLASS_ORDER
from .experiment import stratified_split_indices, stratified_kfold_indices, classification_metrics, multiclass_roc_auc
from .pruning import pessimistic_error_prune, error_based_prune, minimum_error_prune, cost_complexity_path
from .validation_selection import metric_substitution
from .visualization import confusion_matrix_svg, roc_curve_svg, tree_svg

METHODS = ["Unpruned", "Pre-pruning", "REP", "PEP", "EBP", "CCP", "MEP"]
METHOD_DESCRIPTIONS = {
    "Unpruned": "C4.5 R8 induction, no post-pruning (includes R8 build-time collapse)",
    "Pre-pruning": "Depth and minimum-leaf-weight settings selected on inner validation",
    "REP": "Bottom-up; non-increasing error count on inner pruning set",
    "PEP": "Top-down; half-error correction per leaf and one standard error",
    "EBP": "C4.5 R8 AddErrs; subtree replacement and raising; confidence factor tuned",
    "CCP": "Weakest-link path with misclassification risk; subtree selected on inner validation",
    "MEP": "Bottom-up m-estimate with uniform prior; m tuned on inner validation",
}


def score_model(model, X, y):
    start = time.perf_counter()
    predicted = model.predict(X)
    inference = time.perf_counter() - start
    scores, cm, per_class = classification_metrics(y, predicted, CLASS_ORDER)
    probabilities = model.predict_proba(X)[:, [model.classes_.index(c) for c in CLASS_ORDER]]
    auc, _, _ = multiclass_roc_auc(y, probabilities, CLASS_ORDER)
    return {**scores, **auc, **model.stats(), "inference_seconds": inference}, predicted, probabilities, cm, per_class


def fit_families(X_grow, y_grow, X_inner, y_inner):
    """All post-pruning candidates start from copies of the same induction tree."""
    started = time.perf_counter()
    base = C45Tree(max_depth=None, min_samples_leaf=2).fit(X_grow, y_grow)
    base_seconds = time.perf_counter() - started
    fitted, tuning, info = {}, [], {}
    for method in METHODS:
        search_start = time.perf_counter()
        candidates = []
        def add(model, parameters, elapsed):
            values, _, _ = classification_metrics(y_inner, model.predict(X_inner), CLASS_ORDER)
            candidates.append((model, parameters, elapsed, values))
        if method == "Unpruned":
            add(copy.deepcopy(base), {"max_depth": None, "min_samples_leaf": 2}, base_seconds)
        elif method == "Pre-pruning":
            for depth in [4, 6, 8]:
                for leaf in [2, 5, 10]:
                    tick = time.perf_counter()
                    model = C45Tree(max_depth=depth, min_samples_leaf=leaf).fit(X_grow, y_grow)
                    add(model, {"max_depth": depth, "min_samples_leaf": leaf}, time.perf_counter()-tick)
        elif method == "CCP":
            tick = time.perf_counter()
            path = cost_complexity_path(base)
            elapsed = time.perf_counter()-tick
            for step, (alpha, model) in enumerate(path):
                add(model, {"alpha": alpha, "path_step": step, "risk": "misclassification"}, base_seconds+elapsed)
        else:
            parameters = ([{"confidence_factor": cf, "subtree_raising": True} for cf in [.1, .25, .4]] if method == "EBP"
                          else [{"m": m} for m in [1., float(len(CLASS_ORDER)), 10.]] if method == "MEP" else [{}])
            for param in parameters:
                model, tick = copy.deepcopy(base), time.perf_counter()
                if method == "REP":
                    model.reduced_error_prune(X_inner, y_inner)
                    model.pruning_method_, model.pruning_parameters_ = "REP", {"criterion": "error count"}
                elif method == "PEP":
                    pessimistic_error_prune(model)
                elif method == "EBP":
                    error_based_prune(model, X_grow, y_grow, **param)
                else:
                    minimum_error_prune(model, **param)
                add(model, param, base_seconds+time.perf_counter()-tick)
        winner = min(range(len(candidates)), key=lambda i: (-candidates[i][3]["macro_f1"], candidates[i][0].stats()["nodes"], i))
        for i, (model, param, elapsed, values) in enumerate(candidates):
            tuning.append({"method": method, "candidate": i, "parameters": json.dumps(param),
                           "inner_macro_f1": values["macro_f1"], "inner_accuracy": values["accuracy"],
                           "nodes": model.stats()["nodes"], "selected": i == winner})
        model, parameters, fit_seconds, inner = candidates[winner]
        fitted[method] = model
        info[method] = {"parameters": parameters, "fit_seconds": fit_seconds,
                        "search_seconds": time.perf_counter()-search_start, "inner_macro_f1": inner["macro_f1"]}
    return fitted, pd.DataFrame(tuning), info


def _fast_scores(y, pred, k):
    cm = np.bincount(k*y+pred, minlength=k*k).reshape(k, k)
    denominator = cm.sum(axis=0) + cm.sum(axis=1)
    f1 = np.divide(2*np.diag(cm), denominator, out=np.zeros(k), where=denominator > 0)
    return np.trace(cm)/cm.sum(), float(f1.mean())


def paired_uncertainty(y_true, baseline, selected, labels=CLASS_ORDER, repetitions=2000, seed=2026):
    """Paired stratified bootstrap of differences, plus exact McNemar (accuracy)."""
    y = np.array([labels.index(c) for c in y_true])
    a = np.array([labels.index(c) for c in baseline])
    b = np.array([labels.index(c) for c in selected])
    good_a, good_b = a == y, b == y
    helped = int(np.sum(~good_a & good_b))
    harmed = int(np.sum(good_a & ~good_b))
    discordant = helped + harmed
    p_value = min(1., 2*sum(math.comb(discordant, j) for j in range(min(helped, harmed)+1))/2**discordant) if discordant else 1.
    rng, deltas = np.random.default_rng(seed), []
    groups = [np.flatnonzero(y == j) for j in range(len(labels))]
    for _ in range(repetitions):
        ids = np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])
        sa, sb = _fast_scores(y[ids], a[ids], len(labels)), _fast_scores(y[ids], b[ids], len(labels))
        deltas.append(np.subtract(sb, sa))
    ci = np.quantile(deltas, [.025, .975], axis=0)
    observed = np.subtract(_fast_scores(y, b, len(labels)), _fast_scores(y, a, len(labels)))
    return {"n": len(y), "baseline_wrong_selected_correct": helped, "baseline_correct_selected_wrong": harmed,
        "mcnemar_exact_two_sided_p": p_value, "bootstrap_repetitions": repetitions, "bootstrap_seed": seed,
        "delta_accuracy": float(observed[0]), "delta_accuracy_95ci": ci[:, 0].tolist(),
        "delta_macro_f1": float(observed[1]), "delta_macro_f1_95ci": ci[:, 1].tolist(),
        "scope": "Conditional on this previously used balanced holdout; not a population guarantee. Paired folds/repeats are not independent."}


def run_pruning_study(root, repeats=(42, 137), folds=5, seed=42):
    root = Path(root)
    out = root / "outputs/pruning_study"
    for folder in [out, out/"models", out/"figures"]:
        folder.mkdir(parents=True, exist_ok=True)
    source = root/"data/processed/food_model_sample.csv"
    sample = pd.read_csv(source)
    if sample.RecipeId.duplicated().any():
        raise ValueError("Duplicate RecipeId in modeling sample")
    X, y = sample[FEATURES], sample.Class.to_numpy(dtype=object)
    dev, test = stratified_split_indices(y, .2, seed)
    cv_rows, tunings, partitions = [], [], []
    for repeat, repeat_seed in enumerate(repeats, 1):
        for fold, (train, valid) in enumerate(stratified_kfold_indices(y[dev], folds, repeat_seed), 1):
            grow, inner = stratified_split_indices(y[dev[train]], .2, repeat_seed+fold)
            grow, inner, valid = dev[train[grow]], dev[train[inner]], dev[valid]
            models, tuning, infos = fit_families(X.iloc[grow], y[grow], X.iloc[inner], y[inner])
            tuning["repeat"], tuning["fold"], tuning["phase"] = repeat, fold, "development_cv"
            tunings.append(tuning)
            for role, ids in [("grow", grow), ("inner_validation", inner), ("outer_validation", valid)]:
                frame = sample.iloc[ids][["RecipeId", "Class"]].copy()
                frame["repeat"], frame["fold"], frame["role"] = repeat, fold, role
                partitions.append(frame)
            for name, model in models.items():
                values, _, _, _, _ = score_model(model, X.iloc[valid], y[valid])
                train_values, _, _ = classification_metrics(y[grow], model.predict(X.iloc[grow]), CLASS_ORDER)
                cv_rows.append({"repeat": repeat, "fold": fold, "method": name, **values,
                    "grow_rows": len(grow), "inner_rows": len(inner), "fit_seconds": infos[name]["fit_seconds"],
                    "search_seconds": infos[name]["search_seconds"], "train_accuracy": train_values["accuracy"],
                    "train_macro_f1": train_values["macro_f1"], "parameters": json.dumps(infos[name]["parameters"])})
            print(f"Completed pruning CV repeat {repeat}/{len(repeats)}, fold {fold}/{folds}", flush=True)
    cv = pd.DataFrame(cv_rows)
    numeric = ["accuracy", "macro_precision", "macro_recall", "macro_f1", "macro_roc_auc_ovr",
               "nodes", "leaves", "depth", "fit_seconds", "search_seconds", "inference_seconds", "train_accuracy", "train_macro_f1"]
    summary = cv.groupby("method")[numeric].agg(["mean", "std"])
    summary.columns = ["_".join(c) for c in summary.columns]
    summary = summary.reset_index().sort_values(["macro_f1_mean", "nodes_mean", "method"], ascending=[False, True, True]).reset_index(drop=True)
    selected_method = str(summary.iloc[0].method)
    decision = {"selected_method": selected_method, "selection_criterion": "highest mean outer-validation macro-F1; ties: fewer mean nodes, method name",
        "method_scope": METHOD_DESCRIPTIONS, "outer_cv": {"folds": folds, "repeats": len(repeats), "seeds": list(repeats)},
        "sample_sha256": hashlib.sha256(source.read_bytes()).hexdigest(), "split_seed": seed,
        "development_rows": len(dev), "test_rows": len(test), "selected_before_test": True,
        "test_caveat": "Historical fixed holdout, used in earlier project reports; never used to choose methods/settings in this study.",
        "locked_utc": datetime.now(timezone.utc).isoformat()}
    decision["source_sha256"] = {name: hashlib.sha256((root/"src"/name).read_bytes()).hexdigest()
        for name in ["c45_original.py", "pruning.py", "pruning_study.py", "preprocessing_slides.py", "experiment.py"]}
    cv.to_csv(out/"cv_scores.csv", index=False)
    summary.to_csv(out/"cv_summary.csv", index=False)
    pd.concat(partitions, ignore_index=True).to_csv(out/"cv_partitions.csv", index=False)
    (out/"decision.json").write_text(json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8")
    grow, inner = stratified_split_indices(y[dev], .2, seed+204)
    grow, inner = dev[grow], dev[inner]
    models, tuning, infos = fit_families(X.iloc[grow], y[grow], X.iloc[inner], y[inner])
    tuning["phase"], tuning["repeat"], tuning["fold"] = "final_development", 0, 0
    tunings.append(tuning)
    pd.concat(tunings, ignore_index=True).to_csv(out/"inner_tuning_scores.csv", index=False)
    roles = sample[["RecipeId", "Class"]].copy()
    roles["role"] = "test"
    roles.loc[grow, "role"], roles.loc[inner, "role"] = "grow", "inner_validation"
    roles.to_csv(out/"final_partitions.csv", index=False)
    predictions = sample.iloc[test][["RecipeId", "Name", "Class"]].copy()
    rows, curves, aucs, counts = [], [], [], []
    for name, model in models.items():
        scores, pred, proba, cm, per_class = score_model(model, X.iloc[test], y[test])
        training, _, _ = classification_metrics(y[grow], model.predict(X.iloc[grow]), CLASS_ORDER)
        rows.append({"method": name, **scores, "fit_seconds": infos[name]["fit_seconds"],
            "search_seconds": infos[name]["search_seconds"], "train_accuracy": training["accuracy"],
            "train_macro_f1": training["macro_f1"], "grow_rows": len(grow), "inner_rows": len(inner),
            "parameters": json.dumps(infos[name]["parameters"]), "selected": name == selected_method})
        predictions["pred::"+name] = pred
        for j, label in enumerate(CLASS_ORDER):
            predictions[f"score::{name}::{label}"] = proba[:,j]
        _, class_auc, curve = multiclass_roc_auc(y[test], proba, CLASS_ORDER, model=name)
        curves.append(curve); aucs.append(class_auc)
        per_counts = metric_substitution(cm)
        per_counts.insert(0, "method", name)
        counts.append(per_counts)
        slug = name.lower().replace("-", "_")
        cm.to_csv(out/f"confusion_{slug}.csv")
        per_class.to_csv(out/f"per_class_{slug}.csv", index=False)
        pd.DataFrame(model.rules()).to_csv(out/f"rules_{slug}.csv", index=False)
        pd.DataFrame(getattr(model,"pruning_log_",[])).to_csv(out/f"decisions_{slug}.csv",index=False)
        with (out/"models"/(slug+".pkl")).open("wb") as stream:
            pickle.dump(model, stream)
        confusion_matrix_svg(cm, out/"figures"/f"confusion_{slug}.svg", f"{name} - fixed holdout")
    metrics = pd.DataFrame(rows)
    baseline = metrics.loc[metrics.method.eq("Unpruned")].iloc[0]
    metrics["delta_macro_f1_pp"] = 100*(metrics.macro_f1-baseline.macro_f1)
    metrics["delta_accuracy_pp"] = 100*(metrics.accuracy-baseline.accuracy)
    metrics["node_reduction_percent"] = 100*(baseline.nodes-metrics.nodes)/baseline.nodes
    metrics["train_test_accuracy_gap_pp"] = 100*(metrics.train_accuracy-metrics.accuracy)
    metrics.to_csv(out/"test_metrics.csv", index=False)
    predictions.to_csv(out/"heldout_predictions.csv", index=False)
    changed = predictions.loc[predictions["pred::Unpruned"] != predictions["pred::"+selected_method],
                              ["RecipeId", "Name", "Class", "pred::Unpruned", "pred::"+selected_method]].copy()
    changed.to_csv(out/"changed_predictions.csv", index=False)
    pd.concat(counts, ignore_index=True).to_csv(out/"metric_counts.csv", index=False)
    curves, aucs = pd.concat(curves,ignore_index=True),pd.concat(aucs,ignore_index=True)
    curves.to_csv(out/"roc_thresholds_and_areas.csv",index=False)
    aucs.to_csv(out/"roc_auc_per_class.csv",index=False)
    roc_curve_svg(curves, aucs, out/"figures/roc_selected.svg", selected_model=selected_method)
    tree_svg(models[selected_method], out/"figures/tree_selected.svg", f"Selected by development CV: {selected_method}")
    pivot = cv.pivot(index=["repeat","fold"],columns="method",values="macro_f1")
    paired = pivot.subtract(pivot.Unpruned,axis=0)
    paired.to_csv(out/"paired_cv_macro_f1_differences.csv")
    decision["final_parameters"] = {k:v["parameters"] for k,v in infos.items()}
    decision["paired_uncertainty"] = paired_uncertainty(y[test], predictions["pred::Unpruned"].to_numpy(), predictions["pred::"+selected_method].to_numpy())
    decision["completed_utc"] = datetime.now(timezone.utc).isoformat()
    (out/"decision.json").write_text(json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"cv": cv, "summary": summary, "metrics": metrics, "decision": decision, "models": models, "output": out}


if __name__ == "__main__":
    result = run_pruning_study(Path(__file__).resolve().parents[1])
    print(result["summary"][["method","macro_f1_mean","macro_f1_std","nodes_mean"]].to_string(index=False))
    print(result["metrics"][["method","accuracy","macro_f1","macro_roc_auc_ovr","nodes","delta_macro_f1_pp"]].to_string(index=False))
    print("Selected", result["decision"]["selected_method"], flush=True)
