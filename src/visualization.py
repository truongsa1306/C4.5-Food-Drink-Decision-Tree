"""Dependency-light SVG charts generated from observed project results."""

from __future__ import annotations

from html import escape
from pathlib import Path
import math
import pandas as pd


COLORS = ["#2f6b8a", "#e59b3a", "#55805c", "#9a6bad", "#d46a5f", "#4b8b83"]


def _text(x, y, value, size=13, fill="#24313a", anchor="start", weight="normal"):
    return (f'<text x="{x}" y="{y}" font-family="Segoe UI, Arial, sans-serif" '
            f'font-size="{size}" fill="{fill}" text-anchor="{anchor}" font-weight="{weight}">{escape(str(value))}</text>')


def _write(path: str | Path | None, width: int, height: int, body: str, title: str):
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">'
           f'<title>{escape(title)}</title><rect width="100%" height="100%" fill="#ffffff"/>'
           f'{body}</svg>')
    if path is None:
        return svg
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(svg, encoding="utf-8")
    return path


def class_distribution_svg(source_counts: pd.DataFrame, eligible_counts: pd.DataFrame,
                           sampled_counts: pd.DataFrame, path: str | Path | None):
    labels = source_counts["Class"].tolist()
    maps = [
        dict(zip(source_counts["Class"], source_counts["source_category_rows"])),
        dict(zip(eligible_counts["Class"], eligible_counts["eligible_rows"])),
        dict(zip(sampled_counts["Class"], sampled_counts["model_sample_rows"])),
    ]
    titles = ["Selected source categories", "After required-field cleaning", "Balanced model sample"]
    colors = [COLORS[0], COLORS[2], COLORS[1]]
    width, height = 1080, 370
    body = [_text(40, 40, "Food.com class counts through preprocessing", 22, weight="bold")]
    for panel, (mapping, title, color) in enumerate(zip(maps, titles, colors)):
        y0 = 88 + panel * 91
        body.append(_text(40, y0, title, 14, weight="bold"))
        maxval = max(mapping.values()) or 1
        for i, label in enumerate(labels):
            y = y0 + 17 + i * 17
            body.append(_text(40, y + 12, label, 12))
            bar_x, bar_w = 180, 690
            value = int(mapping.get(label, 0))
            w = max(1, int(bar_w * value / maxval))
            body.append(f'<rect x="{bar_x}" y="{y}" width="{w}" height="12" rx="3" fill="{color}"/>')
            body.append(_text(bar_x + w + 8, y + 11, f"{value:,}", 11))
    body.append(_text(40, 356, "Counts are measured from the downloaded CSV; the final sample is capped per class.", 11, fill="#59656c"))
    return _write(path, width, height, "".join(body), "Food.com class counts through preprocessing")


def model_comparison_svg(cv_summary: pd.DataFrame, test_metrics: pd.DataFrame, path: str | Path | None):
    width = 1180
    row_h = 61
    height = 100 + row_h * len(cv_summary) + 35
    body = [_text(36, 36, "Macro F1: development cross-validation and untouched holdout test", 21, weight="bold")]
    left, plot_w, top = 370, 650, 75
    for i, tick in enumerate([0, .25, .5, .75, 1.0]):
        x = left + int(plot_w * tick)
        body.append(f'<line x1="{x}" y1="{top-10}" x2="{x}" y2="{top+len(cv_summary)*row_h}" stroke="#e4e8ea"/>')
        body.append(_text(x, top + len(cv_summary)*row_h + 18, f"{tick:.2f}", 10, anchor="middle"))
    for row_i, (_, cvrow) in enumerate(cv_summary.reset_index(drop=True).iterrows()):
        name = cvrow["model"]
        testrow = test_metrics.loc[test_metrics["model"].eq(name)].iloc[0]
        y = top + row_i * row_h
        cv_mean = float(cvrow["macro_f1_mean"])
        test = float(testrow["macro_f1"])
        body.append(_text(36, y + 19, name, 12))
        body.append(f'<rect x="{left}" y="{y}" width="{plot_w*cv_mean:.1f}" height="15" rx="3" fill="{COLORS[0]}"/>')
        body.append(_text(left + plot_w*cv_mean + 6, y + 12, f"{cv_mean:.3f} ± {float(cvrow['macro_f1_std']):.3f}", 10))
        body.append(f'<rect x="{left}" y="{y+22}" width="{plot_w*test:.1f}" height="15" rx="3" fill="{COLORS[1]}"/>')
        body.append(_text(left + plot_w*test + 6, y + 34, f"{test:.3f}", 10))
    legend_y = height - 6
    body.append(f'<rect x="{left}" y="{legend_y-12}" width="13" height="13" fill="{COLORS[0]}"/>')
    body.append(_text(left+20, legend_y, "5-fold CV mean ± SD", 11))
    body.append(f'<rect x="{left+190}" y="{legend_y-12}" width="13" height="13" fill="{COLORS[1]}"/>')
    body.append(_text(left+210, legend_y, "Holdout test", 11))
    return _write(path, width, height, "".join(body), "C4.5 Food model comparison")


def roc_auc_comparison_svg(cv_summary: pd.DataFrame, test_metrics: pd.DataFrame, path: str | Path | None):
    """Compare measured macro one-vs-rest ROC-AUC across CV and holdout."""
    merged = cv_summary[["model", "macro_roc_auc_ovr_mean", "macro_roc_auc_ovr_std"]].merge(
        test_metrics[["model", "macro_roc_auc_ovr"]], on="model", how="inner"
    )
    width, row_h, left, plot_w, top = 1240, 58, 400, 630, 75
    height = top + row_h * len(merged) + 45
    body = [_text(32, 36, "Macro one-vs-rest ROC-AUC: development CV and final holdout", 21, weight="bold")]
    for tick in [0, .25, .5, .75, 1.0]:
        x = left + int(plot_w * tick)
        body.append(f'<line x1="{x}" y1="{top-10}" x2="{x}" y2="{top+len(merged)*row_h-5}" stroke="#e4e8ea"/>')
        body.append(_text(x, top + len(merged)*row_h + 11, f"{tick:.2f}", 10, anchor="middle"))
    for i, row in enumerate(merged.itertuples(index=False)):
        y = top + i * row_h
        cv = float(row.macro_roc_auc_ovr_mean)
        test = float(row.macro_roc_auc_ovr)
        body.append(_text(30, y+18, row.model, 11))
        body.append(f'<rect x="{left}" y="{y}" width="{plot_w*cv:.1f}" height="15" rx="3" fill="{COLORS[0]}"/>')
        body.append(_text(left+plot_w*cv+6, y+12, f"{cv:.3f} ± {float(row.macro_roc_auc_ovr_std):.3f}", 10))
        body.append(f'<rect x="{left}" y="{y+22}" width="{plot_w*test:.1f}" height="15" rx="3" fill="{COLORS[1]}"/>')
        body.append(_text(left+plot_w*test+6, y+34, f"{test:.3f}", 10))
    body.append(f'<rect x="{left}" y="{height-9}" width="13" height="13" fill="{COLORS[0]}"/>')
    body.append(_text(left+20, height+2, "Development CV mean ± SD", 11))
    body.append(f'<rect x="{left+205}" y="{height-9}" width="13" height="13" fill="{COLORS[1]}"/>')
    body.append(_text(left+225, height+2, "Final holdout", 11))
    return _write(path, width, height+10, "".join(body), "Macro ROC-AUC comparison")


def roc_curve_svg(curves: pd.DataFrame, per_class: pd.DataFrame, path: str | Path | None,
                  selected_model: str = "C4.5-like (gain ratio)"):
    """Draw one-vs-rest ROC curves from held-out scores for a selected model."""
    data = curves.loc[curves["model"].eq(selected_model)]
    aucs = per_class.loc[per_class["model"].eq(selected_model)]
    if data.empty or aucs.empty:
        return None
    width, height, left, top, plot_w, plot_h = 820, 640, 90, 80, 430, 430
    body = [_text(25, 36, f"One-vs-rest ROC — {selected_model}", 19, weight="bold")]
    for tick in [0, .2, .4, .6, .8, 1.0]:
        x = left + plot_w*tick
        y = top + plot_h - plot_h*tick
        body.append(f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{top+plot_h}" stroke="#e5e9eb"/>')
        body.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left+plot_w}" y2="{y:.1f}" stroke="#e5e9eb"/>')
        body.append(_text(x, top+plot_h+20, f"{tick:.1f}", 10, anchor="middle"))
        body.append(_text(left-10, y+4, f"{tick:.1f}", 10, anchor="end"))
    body.append(f'<line x1="{left}" y1="{top+plot_h}" x2="{left+plot_w}" y2="{top}" stroke="#707a80" stroke-dasharray="6 5"/>')
    auc_map = dict(zip(aucs["class"], aucs["roc_auc_ovr"]))
    for i, label in enumerate(data["class"].drop_duplicates()):
        group = data.loc[data["class"].eq(label)].sort_values("fpr", kind="stable")
        points = " ".join(
            f"{left+plot_w*float(row.fpr):.1f},{top+plot_h-plot_h*float(row.tpr):.1f}"
            for row in group.itertuples()
        )
        color = COLORS[i % len(COLORS)]
        body.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="3"/>')
        legend_y = 125 + i*42
        body.append(f'<line x1="570" y1="{legend_y}" x2="605" y2="{legend_y}" stroke="{color}" stroke-width="3"/>')
        body.append(_text(614, legend_y+4, f"{label}: AUC={float(auc_map[label]):.3f}", 12))
    body.append(_text(left+plot_w/2, height-54, "False Positive Rate (FPR)", 12, anchor="middle"))
    body.append(f'<text x="25" y="{top+plot_h/2}" transform="rotate(-90 25 {top+plot_h/2})" font-family="Segoe UI, Arial, sans-serif" font-size="12" fill="#24313a" text-anchor="middle">True Positive Rate (TPR)</text>')
    body.append(_text(570, 345, f"Macro AUC = {float(aucs['roc_auc_ovr'].mean()):.3f}", 14, weight="bold"))
    body.append(_text(570, 375, "Đường chéo: mức phân biệt ngẫu nhiên", 11, fill="#59656c"))
    return _write(path, width, height, "".join(body), "C4.5-like holdout ROC curve")


def confusion_matrix_svg(matrix: pd.DataFrame, path: str | Path | None, title: str):
    labels = list(matrix.index)
    cell = 105
    left, top = 165, 100
    width, height = left + cell*len(labels) + 45, top + cell*len(labels) + 45
    values = matrix.to_numpy(dtype=float)
    maxval = max(1.0, float(values.max()))
    body = [_text(25, 38, title, 20, weight="bold")]
    body.append(_text(left + cell*len(labels)/2, 76, "Predicted class", 13, anchor="middle"))
    body.append(f'<text x="30" y="{top+cell*len(labels)/2}" transform="rotate(-90 30 {top+cell*len(labels)/2})" '
                'font-family="Segoe UI, Arial, sans-serif" font-size="13" fill="#24313a" text-anchor="middle">Actual class</text>')
    for j, label in enumerate(labels):
        body.append(_text(left + j*cell + cell/2, top - 10, label, 11, anchor="middle"))
    for i, label in enumerate(labels):
        body.append(_text(left - 10, top + i*cell + cell/2 + 4, label, 11, anchor="end"))
        for j in range(len(labels)):
            value = int(values[i, j])
            shade = int(245 - 115*value/maxval)
            fill = f"rgb({shade},{min(246,shade+5)},{min(250,shade+10)})"
            x, y = left + j*cell, top + i*cell
            body.append(f'<rect x="{x}" y="{y}" width="{cell-2}" height="{cell-2}" fill="{fill}" stroke="#ffffff"/>')
            body.append(_text(x + cell/2, y + cell/2 + 5, value, 17, fill="#17232b", anchor="middle", weight="bold"))
    body.append(_text(left, height-12, "Rows are actual labels; columns are predicted labels.", 11, fill="#59656c"))
    return _write(path, width, height, "".join(body), title)


def cv_folds_svg(fold_scores: pd.DataFrame, path: str | Path | None):
    models = list(fold_scores["model"].drop_duplicates())
    width, height, left, top, plot_w, plot_h = 1150, 470, 70, 78, 680, 300
    body = [_text(32, 35, "Macro F1 across the five development folds", 21, weight="bold")]
    for tick in [0, .25, .5, .75, 1.0]:
        y = top + plot_h - int(plot_h*tick)
        body.append(f'<line x1="{left}" y1="{y}" x2="{left+plot_w}" y2="{y}" stroke="#e5e9eb"/>')
        body.append(_text(left-10, y+4, f"{tick:.2f}", 10, anchor="end"))
    folds = sorted(fold_scores["fold"].unique())
    for i, fold in enumerate(folds):
        x = left + (plot_w * i / max(1, len(folds)-1))
        body.append(f'<line x1="{x}" y1="{top}" x2="{x}" y2="{top+plot_h}" stroke="#f1f3f4"/>')
        body.append(_text(x, top+plot_h+20, str(fold), 11, anchor="middle"))
    for mi, model in enumerate(models):
        group = fold_scores.loc[fold_scores["model"].eq(model)].sort_values("fold")
        coords = []
        for _, row in group.iterrows():
            x = left + (plot_w * (int(row["fold"])-1) / max(1, len(folds)-1))
            y = top + plot_h - plot_h*float(row["macro_f1"])
            coords.append((x,y))
        points = " ".join(f"{x:.1f},{y:.1f}" for x,y in coords)
        color = COLORS[mi % len(COLORS)]
        body.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2"/>')
        for x,y in coords:
            body.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{color}"/>')
        legend_y = 75 + mi*28
        body.append(f'<line x1="790" y1="{legend_y}" x2="820" y2="{legend_y}" stroke="{color}" stroke-width="3"/>')
        body.append(_text(828, legend_y+4, model, 11))
    body.append(_text(left+plot_w/2, height-8, "Fold", 11, anchor="middle"))
    return _write(path, width, height, "".join(body), "Cross-validation fold scores")


def feature_importance_svg(importance: pd.DataFrame, path: str | Path | None):
    preferred = ["C4.5-like (gain ratio)", "Random forest (10 custom CART trees)"]
    data = importance[importance["model"].isin(preferred)].copy()
    if data.empty:
        return None
    rows = []
    for model in preferred:
        part = data.loc[data["model"].eq(model)].nlargest(8, "importance")
        rows.extend((model, row.feature, float(row.importance)) for row in part.itertuples())
    width, height = 1080, max(310, 70 + len(rows)*27)
    body = [_text(32, 36, "Largest learned feature contributions", 20, weight="bold")]
    maxv = max([r[2] for r in rows] or [1])
    for i, (model, feature, value) in enumerate(rows):
        y = 68 + i*27
        body.append(_text(32, y+12, feature, 11))
        x, barw = 240, 500*value/maxv
        color = COLORS[preferred.index(model)]
        body.append(f'<rect x="{x}" y="{y}" width="{barw:.1f}" height="16" rx="3" fill="{color}"/>')
        body.append(_text(x+barw+6, y+12, f"{value:.3f}", 10))
        body.append(_text(830, y+12, model, 10, fill="#59656c"))
    return _write(path, width, height, "".join(body), "Feature importance comparison")


def tree_svg(model, path: str | Path | None, title: str = "Learned C4.5-like tree"):
    if not hasattr(model, "root") or model.root is None:
        return None
    # Lay out leaves left-to-right and center each parent over its child roots.
    positions = {}
    leaf_counter = [0]

    def place(node):
        if node.is_leaf:
            x = leaf_counter[0] * 190 + 100
            leaf_counter[0] += 1
        else:
            lx = place(node.left)
            rx = place(node.right)
            x = (lx + rx) / 2
        positions[node.node_id] = (x, node.depth*105 + 90)
        return x

    place(model.root)
    max_x = max(x for x, _ in positions.values()) + 120
    max_y = max(y for _, y in positions.values()) + 90
    width, height = max(1050, int(max_x)), max(560, int(max_y))
    body = [_text(25, 34, title, 20, weight="bold")]
    nodes = []
    stack = [model.root]
    while stack:
        node = stack.pop()
        nodes.append(node)
        if not node.is_leaf:
            stack.extend([node.right, node.left])
            px, py = positions[node.node_id]
            for child, branch in [(node.left, f"<= {node.threshold:.4g}"), (node.right, f"> {node.threshold:.4g}")]:
                cx, cy = positions[child.node_id]
                midx, midy = (px+cx)/2, (py+cy)/2
                body.append(f'<line x1="{px}" y1="{py+23}" x2="{cx}" y2="{cy-23}" stroke="#8a969c" stroke-width="1.5"/>')
                body.append(_text(midx, midy-2, branch, 9, fill="#59656c", anchor="middle"))
    for node in nodes:
        x, y = positions[node.node_id]
        fill = "#e8f2f4" if not node.is_leaf else "#e9f3e9"
        if node.is_leaf:
            label = f"Predict: {node.prediction}"
        else:
            label = f"{node.feature}?"
        body.append(f'<rect x="{x-76}" y="{y-23}" width="152" height="48" rx="8" fill="{fill}" stroke="#75909c"/>')
        body.append(_text(x, y-3, label, 11, anchor="middle", weight="bold"))
        extra = f"n={node.n_samples}; {node.node_id}"
        if not node.is_leaf:
            extra += f"; GR={node.gain_ratio:.3f}"
        body.append(_text(x, y+14, extra, 9, anchor="middle", fill="#59656c"))
    return _write(path, width, height, "".join(body), title)
