"""Run preprocessing, CV, holdout evaluation, visualizations, and report."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import pickle
import platform
import sys
import time
from datetime import datetime, timezone
import pandas as pd

from src.data import CLASS_ORDER, FEATURES, prepare_food_data
from src.experiment import run_experiment
from src.validation_selection import run_validation_selection
from src.pruning_study import run_pruning_study
from src.study_plots import build_study_plots
from src.report import build_report
from src.visualization import (
    class_distribution_svg, confusion_matrix_svg, cv_folds_svg,
    feature_importance_svg, model_comparison_svg, roc_auc_comparison_svg,
    roc_curve_svg, tree_svg,
)
from make_notebooks import build_notebooks
from execute_notebooks import execute_notebooks


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main(argv=None):
    project_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default="data/raw/recipes.csv", help="Path to the real Food.com recipes.csv")
    parser.add_argument("--per-class", type=int, default=500, help="Maximum eligible recipes per class")
    parser.add_argument("--folds", type=int, default=5, help="Stratified development folds")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sampling and splitting")
    parser.add_argument("--test-size", type=float, default=0.2, help="Final holdout fraction")
    args = parser.parse_args(argv)
    raw_path = Path(args.csv)
    if not raw_path.is_absolute():
        raw_path = project_root / raw_path
    if not raw_path.is_file():
        parser.error(f"CSV not found at {raw_path}; see data/DATA_SOURCE.md")
    if args.folds < 2:
        parser.error("--folds must be at least 2")
    if args.test_size != 0.2:
        parser.error("The current paired pruning study fixes --test-size=0.2 for comparable partitions.")
    os.environ.update(C45_RAW_CSV=str(raw_path), C45_PER_CLASS=str(args.per_class),
                      C45_SEED=str(args.seed), C45_FOLDS=str(args.folds))

    started = time.perf_counter()
    header = pd.read_csv(raw_path, nrows=0).columns.tolist()
    raw_bytes = raw_path.stat().st_size
    sample, audit, eligible_counts = prepare_food_data(
        raw_path, project_root, max_per_class=args.per_class, random_state=args.seed
    )
    print(f"Prepared {len(sample):,} real recipe rows from {raw_bytes:,} bytes.")
    results = run_experiment(sample, project_root, test_size=args.test_size,
                             n_splits=args.folds, random_state=args.seed)

    figures = project_root / "outputs" / "figures"
    tables = project_root / "outputs" / "tables"
    source_counts = pd.read_csv(tables / "source_class_counts.csv")
    sampled_counts = pd.read_csv(tables / "model_sample_class_counts.csv")
    class_distribution_svg(source_counts, eligible_counts, sampled_counts, figures / "class_distribution.svg")
    model_comparison_svg(results["cv_summary"], results["test_metrics"], figures / "model_comparison.svg")
    roc_auc_comparison_svg(results["cv_summary"], results["test_metrics"], figures / "roc_auc_comparison.svg")
    roc_curve_svg(results["holdout_roc_curves"], results["holdout_roc_auc_per_class"],
                  figures / "roc_c4_5_like_gain_ratio.svg")
    cv_folds_svg(results["fold_scores"], figures / "cv_fold_scores.svg")
    confusion_matrix_svg(results["matrices"]["C4.5-like (gain ratio)"],
                         figures / "confusion_c4_5_like_gain_ratio.svg",
                         "C4.5-like Gain Ratio — holdout confusion matrix")
    confusion_matrix_svg(results["matrices"]["C4.5-like + reduced-error pruning"],
                         figures / "confusion_c4_5_like_reduced_error_pruning.svg",
                         "C4.5-like + reduced-error pruning — holdout confusion matrix")
    feature_importance_svg(pd.read_csv(tables / "feature_importance.csv"), figures / "feature_importance.svg")
    tree_svg(results["fitted"]["C4.5-like (gain ratio)"], figures / "c45_like_tree.svg",
             "C4.5-like Gain Ratio tree learned on development data")
    tree_svg(results["fitted"]["C4.5-like + reduced-error pruning"], figures / "c45_like_pruned_tree.svg",
             "Reduced-error pruned C4.5-like tree")

    model_dir = project_root / "outputs" / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    for name, path in [
        ("C4.5-like (gain ratio)", model_dir / "c45_like_unpruned.pkl"),
        ("C4.5-like + reduced-error pruning", model_dir / "c45_like_pruned.pkl"),
    ]:
        with path.open("wb") as stream:
            pickle.dump(results["fitted"][name], stream, protocol=pickle.HIGHEST_PROTOCOL)

    metadata = {
        "dataset_name": "Food.com recipes.csv",
        "canonical_dataset_page": "https://www.kaggle.com/datasets/irkaal/foodcom-recipes-and-reviews",
        "downloaded_from_mirror": "https://huggingface.co/datasets/untitledwebsite123/food-recipes",
        "raw_path": "data/raw/recipes.csv" if raw_path == project_root / "data/raw/recipes.csv" else str(raw_path),
        "raw_bytes": raw_bytes,
        "raw_sha256": sha256_file(raw_path),
        "raw_rows": int(pd.read_csv(raw_path, usecols=["RecipeId"]).shape[0]),
        "raw_columns": len(header),
        "raw_columns_list": header,
        "sample_rows": len(sample),
        "eligible_class_counts": dict(zip(eligible_counts["Class"], eligible_counts["eligible_rows"].astype(int))),
        "sample_class_counts": dict(zip(sampled_counts["Class"], sampled_counts["model_sample_rows"].astype(int))),
        "features": FEATURES,
        "target": "Class",
        "class_order": CLASS_ORDER,
        "random_seed": args.seed,
        "max_rows_per_class": args.per_class,
        "final_test_fraction": args.test_size,
        "stratified_cv_folds": args.folds,
        "models": results["test_metrics"]["model"].tolist(),
        "roc_auc_method": "multiclass one-vs-rest; macro and support-weighted means; tie-aware trapezoidal integration",
        "holdout_macro_roc_auc_ovr": dict(zip(results["test_metrics"]["model"],
                                               results["test_metrics"]["macro_roc_auc_ovr"].astype(float))),
        "holdout_weighted_roc_auc_ovr": dict(zip(results["test_metrics"]["model"],
                                                  results["test_metrics"]["weighted_roc_auc_ovr"].astype(float))),
        "python_version": sys.version,
        "platform": platform.platform(),
        "run_completed_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds_including_report": round(time.perf_counter() - started, 3),
    }
    (project_root / "outputs" / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    report_path = build_report(project_root, audit, eligible_counts, sample, results,
                               source_rows=metadata["raw_rows"], source_columns=len(header))
    selection = run_validation_selection(project_root, seed=args.seed)
    print("Historical REP-only selection parameters:", selection["decision"]["parameters"])
    study = run_pruning_study(project_root, repeats=(args.seed,args.seed+95),folds=args.folds,seed=args.seed)
    build_study_plots(project_root)
    print("Current pruning method selected by development CV:",study["decision"]["selected_method"])
    print("Current complete study: notebooks 00 and 06. Report printed below is the historical C4.5-like report.")
    notebook_paths = build_notebooks(project_root)
    execute_notebooks(notebook_paths, project_root)
    print("Current paired-pruning holdout summary:")
    print(pd.read_csv(project_root/'outputs/pruning_study/test_metrics.csv')[[
        'method','accuracy','macro_f1','macro_roc_auc_ovr','nodes','selected']].to_string(index=False))
    print(f"Report: {report_path}")
    print(f"Generated and executed {len(notebook_paths)} review/demo notebooks with saved outputs.")
    print(f"Runtime before final report/notebook write: {time.perf_counter() - started:.1f}s")
    return results


if __name__ == "__main__":
    main()
