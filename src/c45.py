"""Small, inspectable numeric decision trees for the C4.5 teaching project.

The implementation is deliberately described as C4.5-like. It uses numeric
binary thresholds and gain ratio with an average-information-gain guard, but
does not implement every detail of Quinlan's C4.5 Release 8.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import numpy as np
import pandas as pd


def _entropy(counts: np.ndarray) -> float:
    counts = np.asarray(counts, dtype=float)
    total = float(counts.sum())
    if total <= 0:
        return 0.0
    p = counts[counts > 0] / total
    return float(-(p * np.log2(p)).sum())


def entropy(labels) -> float:
    """Shannon entropy H(Y) in bits."""
    _, counts = np.unique(np.asarray(labels, dtype=object), return_counts=True)
    return _entropy(counts)


@dataclass
class Node:
    node_id: str
    depth: int
    n_samples: int
    class_counts: dict[str, int]
    prediction: str
    is_leaf: bool = True
    reason: str = ""
    feature: str | None = None
    threshold: float | None = None
    information_gain: float = 0.0
    gain_ratio: float = 0.0
    gini_reduction: float = 0.0
    left: "Node | None" = None
    right: "Node | None" = None


class C45LikeTree:
    """Binary numeric tree with gain-ratio, information-gain, or Gini splits."""

    def __init__(
        self,
        criterion: str = "gain_ratio",
        max_depth: int = 6,
        min_samples_leaf: int = 5,
        min_gain: float = 1e-10,
        max_features: int | str | None = None,
        random_state: int = 42,
    ):
        if criterion not in {"gain_ratio", "information_gain", "gini"}:
            raise ValueError("criterion must be gain_ratio, information_gain, or gini")
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.min_gain = min_gain
        self.max_features = max_features
        self.random_state = random_state
        self.root: Node | None = None
        self.classes_: list[str] = []
        self.feature_names_: list[str] = []
        self.feature_importances_: np.ndarray | None = None
        self._rng = np.random.default_rng(random_state)

    def fit(self, X: pd.DataFrame, y) -> "C45LikeTree":
        if len(X) != len(y) or len(X) == 0:
            raise ValueError("X and y must have the same nonzero length")
        self.feature_names_ = list(X.columns)
        values = np.asarray(X, dtype=float)
        labels = np.asarray(y, dtype=object)
        if not np.isfinite(values).all():
            raise ValueError("X must contain only finite numeric values")
        self.classes_ = sorted(np.unique(labels).tolist())
        self._rng = np.random.default_rng(self.random_state)
        self._importance_raw = np.zeros(len(self.feature_names_), dtype=float)
        self.root = self._grow(values, labels, depth=0, node_id="N0")
        total = float(self._importance_raw.sum())
        self.feature_importances_ = self._importance_raw / total if total > 0 else self._importance_raw
        return self

    def _best_feature_indices(self) -> list[int]:
        p = len(self.feature_names_)
        if self.max_features is None or p == 0:
            return list(range(p))
        if self.max_features == "sqrt":
            count = max(1, int(math.sqrt(p)))
        elif isinstance(self.max_features, int):
            count = max(1, min(p, self.max_features))
        else:
            raise ValueError("max_features must be None, an int, or 'sqrt'")
        return sorted(self._rng.choice(p, size=count, replace=False).tolist())

    def _feature_candidate(self, x: np.ndarray, y: np.ndarray, feature_i: int) -> dict | None:
        n = len(y)
        order = np.argsort(x[:, feature_i], kind="mergesort")
        sorted_x = x[order, feature_i]
        sorted_y = y[order]
        boundary = np.flatnonzero(sorted_x[:-1] < sorted_x[1:])
        if boundary.size == 0:
            return None
        boundary = boundary[
            (boundary + 1 >= self.min_samples_leaf)
            & (n - boundary - 1 >= self.min_samples_leaf)
        ]
        if boundary.size == 0:
            return None

        class_to_i = {label: i for i, label in enumerate(self.classes_)}
        encoded = np.fromiter((class_to_i[label] for label in sorted_y), dtype=np.int64, count=n)
        one_hot = np.zeros((n, len(self.classes_)), dtype=np.int32)
        one_hot[np.arange(n), encoded] = 1
        cumulative = np.cumsum(one_hot, axis=0)
        left_counts = cumulative[boundary].astype(float)
        parent_counts = np.bincount(encoded, minlength=len(self.classes_)).astype(float)
        right_counts = parent_counts[None, :] - left_counts
        left_n = boundary + 1
        right_n = n - left_n
        parent_h = _entropy(parent_counts)
        left_h = np.array([_entropy(row) for row in left_counts])
        right_h = np.array([_entropy(row) for row in right_counts])
        weighted_h = (left_n * left_h + right_n * right_h) / n
        gains = parent_h - weighted_h
        parts = np.column_stack((left_n / n, right_n / n))
        split_info = -(parts * np.log2(parts)).sum(axis=1)
        ratios = np.divide(gains, split_info, out=np.zeros_like(gains), where=split_info > 0)

        gini_parent = 1.0 - float(np.square(parent_counts / n).sum())
        gini_children = (left_n * (1.0 - np.square(left_counts / left_n[:, None]).sum(axis=1))
                         + right_n * (1.0 - np.square(right_counts / right_n[:, None]).sum(axis=1))) / n
        gini_reductions = gini_parent - gini_children

        # Keep the best information-gain threshold for this feature. C4.5's
        # feature-level guard is applied across these candidates in _best_split.
        best_i = int(np.argmax(gini_reductions if self.criterion == "gini" else gains))
        if gains[best_i] < self.min_gain:
            return None
        lo = float(sorted_x[boundary[best_i]])
        hi = float(sorted_x[boundary[best_i] + 1])
        return {
            "feature_i": feature_i,
            "feature": self.feature_names_[feature_i],
            "threshold": lo + (hi - lo) / 2.0,
            "gain": float(gains[best_i]),
            "gain_ratio": float(ratios[best_i]),
            "gini_reduction": float(gini_reductions[best_i]),
        }

    def _best_split(self, x: np.ndarray, y: np.ndarray) -> dict | None:
        candidates = [
            c for i in self._best_feature_indices()
            if (c := self._feature_candidate(x, y, i)) is not None
        ]
        if not candidates:
            return None
        if self.criterion == "gain_ratio":
            average_gain = float(np.mean([c["gain"] for c in candidates]))
            eligible = [c for c in candidates if c["gain"] + 1e-15 >= average_gain]
            return max(eligible, key=lambda c: (c["gain_ratio"], c["gain"], -c["feature_i"]))
        if self.criterion == "information_gain":
            return max(candidates, key=lambda c: (c["gain"], -c["feature_i"]))
        return max(candidates, key=lambda c: (c["gini_reduction"], c["gain"], -c["feature_i"]))

    def _grow(self, x: np.ndarray, y: np.ndarray, depth: int, node_id: str) -> Node:
        labels, counts = np.unique(y, return_counts=True)
        count_map = {str(label): int(n) for label, n in zip(labels, counts)}
        majority = min(count_map, key=lambda label: (-count_map[label], label))
        node = Node(node_id, depth, len(y), count_map, majority)
        if len(labels) == 1:
            node.reason = "pure node"
            return node
        if depth >= self.max_depth:
            node.reason = "max_depth"
            return node
        if len(y) < 2 * self.min_samples_leaf:
            node.reason = "too_few_samples_for_split"
            return node
        split = self._best_split(x, y)
        if split is None:
            node.reason = "no_valid_positive_gain_split"
            return node
        left_mask = x[:, split["feature_i"]] <= split["threshold"]
        if not left_mask.any() or left_mask.all():
            node.reason = "empty_child_guard"
            return node
        node.is_leaf = False
        node.feature = split["feature"]
        node.threshold = split["threshold"]
        node.information_gain = split["gain"]
        node.gain_ratio = split["gain_ratio"]
        node.gini_reduction = split["gini_reduction"]
        self._importance_raw[split["feature_i"]] += max(split["gain"], 0.0) * len(y)
        node.left = self._grow(x[left_mask], y[left_mask], depth + 1, f"{node_id}L")
        node.right = self._grow(x[~left_mask], y[~left_mask], depth + 1, f"{node_id}R")
        return node

    def _leaf_for(self, row: np.ndarray, node: Node | None = None) -> Node:
        node = node or self.root
        if node is None:
            raise RuntimeError("Tree has not been fitted")
        while not node.is_leaf:
            i = self.feature_names_.index(node.feature)
            node = node.left if row[i] <= node.threshold else node.right
        return node

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.root is None:
            raise RuntimeError("Tree has not been fitted")
        values = np.asarray(X[self.feature_names_], dtype=float)
        return np.asarray([self._leaf_for(row).prediction for row in values], dtype=object)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        values = np.asarray(X[self.feature_names_], dtype=float)
        output = np.zeros((len(values), len(self.classes_)), dtype=float)
        class_index = {label: i for i, label in enumerate(self.classes_)}
        for r, row in enumerate(values):
            counts = self._leaf_for(row).class_counts
            total = sum(counts.values())
            for label, count in counts.items():
                output[r, class_index[label]] = count / total
        return output

    def explain(self, row: pd.Series | dict) -> dict:
        if self.root is None:
            raise RuntimeError("Tree has not been fitted")
        values = np.asarray([row[name] for name in self.feature_names_], dtype=float)
        node = self.root
        path = []
        while not node.is_leaf:
            goes_left = values[self.feature_names_.index(node.feature)] <= node.threshold
            path.append({
                "node": node.node_id,
                "rule": f"{node.feature} {'<=' if goes_left else '>'} {node.threshold:.6g}",
                "feature": node.feature,
                "threshold": node.threshold,
                "information_gain": node.information_gain,
                "gain_ratio": node.gain_ratio,
                "training_class_counts": node.class_counts,
                "branch": "left" if goes_left else "right",
            })
            node = node.left if goes_left else node.right
        total = sum(node.class_counts.values())
        probabilities = {label: node.class_counts.get(label, 0) / total for label in self.classes_}
        return {
            "prediction": node.prediction,
            "leaf_class_counts": node.class_counts,
            "leaf_samples": node.n_samples,
            "probabilities": probabilities,
            "path": path,
            "plain_language": (
                f"This recipe is predicted as {node.prediction}. The decision follows "
                f"{len(path)} measured nutrition, time, or serving comparisons in the learned tree."
            ),
        }

    def reduced_error_prune(self, X_validation: pd.DataFrame, y_validation) -> "C45LikeTree":
        """Bottom-up reduced-error pruning using validation misclassification count."""
        if self.root is None:
            raise RuntimeError("Tree has not been fitted")
        values = np.asarray(X_validation[self.feature_names_], dtype=float)
        labels = np.asarray(y_validation, dtype=object)

        def prune(node: Node, rows: np.ndarray, targets: np.ndarray) -> None:
            if node.is_leaf:
                return
            feature_i = self.feature_names_.index(node.feature)
            left_mask = rows[:, feature_i] <= node.threshold
            if node.left is not None:
                prune(node.left, rows[left_mask], targets[left_mask])
            if node.right is not None:
                prune(node.right, rows[~left_mask], targets[~left_mask])
            # A node without validation examples is kept: the pruning set gives
            # no evidence that replacing its subtree would improve generalization.
            if len(targets) == 0:
                return
            subtree_predictions = np.asarray([self._predict_from_node(row, node) for row in rows], dtype=object)
            subtree_errors = int(np.sum(subtree_predictions != targets))
            leaf_errors = int(np.sum(targets != node.prediction))
            if leaf_errors <= subtree_errors:
                node.is_leaf = True
                node.reason = "reduced_error_pruned"
                node.feature = None
                node.threshold = None
                node.left = None
                node.right = None

        prune(self.root, values, labels)
        return self

    def _predict_from_node(self, row: np.ndarray, node: Node) -> str:
        while not node.is_leaf:
            feature_i = self.feature_names_.index(node.feature)
            node = node.left if row[feature_i] <= node.threshold else node.right
        return node.prediction

    def stats(self) -> dict[str, int]:
        if self.root is None:
            return {"nodes": 0, "leaves": 0, "depth": 0}
        nodes = leaves = deepest = 0
        stack = [self.root]
        while stack:
            node = stack.pop()
            nodes += 1
            deepest = max(deepest, node.depth)
            if node.is_leaf:
                leaves += 1
            else:
                stack.extend([node.left, node.right])
        return {"nodes": nodes, "leaves": leaves, "depth": deepest}

    def rules(self) -> list[dict]:
        """Return readable root-to-leaf rules for reporting and notebook demos."""
        if self.root is None:
            return []
        result = []

        def walk(node: Node, conditions: list[str]) -> None:
            if node.is_leaf:
                result.append({
                    "rules": " AND ".join(conditions) if conditions else "TRUE",
                    "prediction": node.prediction,
                    "samples": node.n_samples,
                    "class_counts": node.class_counts,
                })
                return
            walk(node.left, conditions + [f"{node.feature} <= {node.threshold:.6g}"])
            walk(node.right, conditions + [f"{node.feature} > {node.threshold:.6g}"])

        walk(self.root, [])
        return result


class SmallRandomForest:
    """A compact custom CART forest used as a reproducible comparison baseline."""

    def __init__(self, n_estimators: int = 10, max_depth: int = 6,
                 min_samples_leaf: int = 5, random_state: int = 42):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state
        self.trees: list[C45LikeTree] = []
        self.classes_: list[str] = []
        self.feature_names_: list[str] = []
        self.feature_importances_: np.ndarray | None = None

    def fit(self, X: pd.DataFrame, y) -> "SmallRandomForest":
        labels = np.asarray(y, dtype=object)
        self.classes_ = sorted(np.unique(labels).tolist())
        self.feature_names_ = list(X.columns)
        rng = np.random.default_rng(self.random_state)
        self.trees = []
        importances = []
        n = len(X)
        for i in range(self.n_estimators):
            sample_idx = rng.integers(0, n, size=n)
            tree = C45LikeTree(
                criterion="gini", max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf, max_features="sqrt",
                random_state=self.random_state + i + 1,
            ).fit(X.iloc[sample_idx].reset_index(drop=True), labels[sample_idx])
            self.trees.append(tree)
            importances.append(tree.feature_importances_)
        self.feature_importances_ = np.mean(importances, axis=0)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if not self.trees:
            raise RuntimeError("Forest has not been fitted")
        p = np.zeros((len(X), len(self.classes_)), dtype=float)
        class_index = {label: i for i, label in enumerate(self.classes_)}
        for tree in self.trees:
            tree_p = tree.predict_proba(X)
            for j, label in enumerate(tree.classes_):
                p[:, class_index[label]] += tree_p[:, j]
        return p / len(self.trees)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        p = self.predict_proba(X)
        return np.asarray([self.classes_[i] for i in p.argmax(axis=1)], dtype=object)
