"""C4.5 tree induction (Quinlan Release 8) with optional reduced-error pruning.

Implements numeric/discrete tests, the average-gain guard, the R8 numeric
threshold cost, and fractional routing of unknown values. The deliberately
retained REP pruning is NOT C4.5's original error-based pruning/subtree raising.
No claim of binary equivalence with the historical C executable is made.
References and the implemented default options are documented in README.md.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
import pandas as pd


def weighted_entropy(counts):
    counts = np.asarray(counts, dtype=float)
    total = counts.sum(axis=-1, keepdims=True)
    p = np.divide(counts, total, out=np.zeros_like(counts), where=total > 0)
    logs = np.zeros_like(p)
    np.log2(p, out=logs, where=p > 0)
    return -(p * logs).sum(axis=-1)


@dataclass
class C45Node:
    node_id: str
    depth: int
    n_samples: float
    class_counts: dict
    prediction: str
    is_leaf: bool = True
    reason: str = ""
    feature: str | None = None
    feature_i: int | None = None
    threshold: float | None = None
    kind: str | None = None
    information_gain: float = 0.0
    raw_gain: float = 0.0
    threshold_cost: float = 0.0
    gain_ratio: float = 0.0
    children: dict = field(default_factory=dict)
    branch_weights: dict = field(default_factory=dict)
    training_errors: float = 0.0

    @property
    def left(self):
        return self.children.get(0)

    @property
    def right(self):
        return self.children.get(1)


class C45Tree:
    """Default R8 induction, optional depth cap, and separately requested REP.

    Numeric min_samples_leaf follows R8's dynamic minimum split heuristic;
    categorical tests require at least two branches of this minimum weight.
    Missing values: None, NaN, pd.NA, or '?'. Infinite numbers are invalid.
    Unseen categories at inference are routed as unknown values.
    """
    def __init__(self, max_depth=None, min_samples_leaf=2, categorical_features=None):
        if max_depth is not None and (not isinstance(max_depth, int) or max_depth < 0):
            raise ValueError("max_depth must be None or a nonnegative integer")
        if not isinstance(min_samples_leaf, int) or min_samples_leaf < 1:
            raise ValueError("min_samples_leaf must be a positive integer")
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.categorical_features = categorical_features
        self.root = None

    def _encode(self, X, fitting=False):
        if not isinstance(X, pd.DataFrame) or X.columns.has_duplicates:
            raise ValueError("X must be a DataFrame with unique column names")
        missing = set(self.feature_names_) - set(X.columns)
        if missing:
            raise ValueError(f"Missing feature columns: {sorted(missing)}")
        columns = []
        for feature in self.feature_names_:
            col = X[feature].copy().replace("?", np.nan)
            if self.feature_types_[feature] == "numeric":
                try:
                    values = pd.to_numeric(col, errors="raise").to_numpy(dtype=float, na_value=np.nan)
                except (ValueError, TypeError) as error:
                    raise ValueError(f"Non-numeric value in {feature}") from error
                if np.isinf(values).any():
                    raise ValueError(f"Infinite value in {feature}")
                if fitting:
                    self.numeric_values_[feature] = np.unique(values[np.isfinite(values)])
            else:
                if fitting:
                    self.categories_[feature] = sorted(col.dropna().map(str).unique().tolist())
                mapping = {v: i for i, v in enumerate(self.categories_[feature])}
                values = col.map(lambda v: np.nan if pd.isna(v) else mapping.get(str(v), np.nan)).to_numpy(dtype=float)
            columns.append(values)
        return np.column_stack(columns)

    def fit(self, X, y, sample_weight=None):
        labels = np.asarray(y, dtype=object)
        if labels.ndim != 1 or len(X) != len(labels) or len(X) == 0 or len(X.columns) == 0:
            raise ValueError("X and y need the same nonzero row count and at least one feature")
        if pd.isna(labels).any():
            raise ValueError("Target labels cannot be missing")
        weights = np.ones(len(X)) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        if weights.shape != (len(X),) or not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
            raise ValueError("sample_weight must be finite, nonnegative, and have positive total")
        active = weights > 0
        X, labels, weights = X.iloc[active].reset_index(drop=True), labels[active].astype(str), weights[active]
        self.feature_names_ = list(X.columns)
        explicit = set(self.categorical_features or [])
        if explicit - set(self.feature_names_):
            raise ValueError("Unknown categorical feature")
        self.feature_types_ = {f: ("categorical" if f in explicit or not pd.api.types.is_numeric_dtype(X[f])
                                  or pd.api.types.is_bool_dtype(X[f]) else "numeric") for f in self.feature_names_}
        self.classes_ = sorted(np.unique(labels).tolist())
        encoded_y = np.array([self.classes_.index(label) for label in labels])
        self.categories_, self.numeric_values_ = {}, {}
        x = self._encode(X, fitting=True)
        self.training_rows_ = len(X)
        self.pruning_log_ = []
        self.pruning_stats_ = None
        # R8 excludes high-cardinality discrete tests from the mean-gain pool
        # unless every feature has that many possible values.
        self._cardinalities = [len(self.categories_.get(f, [])) for f in self.feature_names_]
        self._all_high_cardinality = all(n >= .3 * len(X) for n in self._cardinalities)
        self.root = self._grow(x, encoded_y, weights, 0, "N0", set())
        self._refresh_importance()
        return self

    def _counts(self, y, w):
        return np.bincount(y, weights=w, minlength=len(self.classes_))

    def _candidate(self, x, y, w, i):
        col = x[:, i]
        known = np.isfinite(col)
        total, known_weight = float(w.sum()), float(w[known].sum())
        if known_weight < 2 * self.min_samples_leaf:
            return None
        missing_weight = max(0.0, total - known_weight)
        parent_counts = self._counts(y[known], w[known])
        base = float(weighted_entropy(parent_counts))
        f = self.feature_names_[i]
        if self.feature_types_[f] == "numeric":
            order = np.argsort(col[known], kind="stable")
            values, targets, weights = col[known][order], y[known][order], w[known][order]
            cumulative_weight = np.cumsum(weights)
            minimum = max(self.min_samples_leaf, min(25.0, .1 * known_weight / len(self.classes_)))
            boundaries = np.flatnonzero((values[:-1] < values[1:] - 1e-5)
                & (cumulative_weight[:-1] >= minimum - 1e-10)
                & (known_weight - cumulative_weight[:-1] >= minimum - 1e-10))
            if not len(boundaries):
                return None
            counts = np.zeros((len(values), len(self.classes_)))
            counts[np.arange(len(values)), targets] = weights
            left = np.cumsum(counts, axis=0)[boundaries]
            right = np.maximum(0, parent_counts - left)
            left_w = cumulative_weight[boundaries]
            right_w = known_weight - left_w
            raw = known_weight / total * (base - (left_w * weighted_entropy(left) + right_w * weighted_entropy(right)) / known_weight)
            cost = float(np.log2(len(boundaries)) / total)
            gains = raw - cost
            best = int(np.argmax(gains))
            if gains[best] <= 0:
                return None
            b = boundaries[best]
            midpoint = values[b] / 2 + values[b + 1] / 2
            # R8 snaps to the greatest globally observed training value below
            # the midpoint; no validation/test values participate.
            all_values = self.numeric_values_[f]
            threshold = float(all_values[np.searchsorted(all_values, midpoint, side="right") - 1])
            split_info = float(weighted_entropy([missing_weight, left_w[best], right_w[best]]))
            masses = {0: float(left_w[best]), 1: float(right_w[best])}
            result = {"kind": "numeric", "threshold": threshold, "gain": float(gains[best]),
                      "raw_gain": float(raw[best]), "threshold_cost": cost, "tries": len(boundaries)}
        else:
            counts = np.zeros((len(self.categories_[f]), len(self.classes_)))
            np.add.at(counts, (col[known].astype(int), y[known]), w[known])
            masses_array = counts.sum(axis=1)
            if np.count_nonzero(masses_array >= self.min_samples_leaf - 1e-10) < 2:
                return None
            gain = known_weight / total * (base - float(np.dot(masses_array, weighted_entropy(counts))) / known_weight)
            masses = dict(enumerate(map(float, masses_array)))
            split_info = float(weighted_entropy([missing_weight, *masses_array]))
            result = {"kind": "categorical", "threshold": None, "gain": max(0., gain),
                      "raw_gain": max(0., gain), "threshold_cost": 0., "tries": 1}
        if split_info <= 1e-12:
            return None
        return {**result, "feature": f, "feature_i": i, "split_info": split_info,
                "gain_ratio": result["gain"] / split_info,
                "branch_weights": {key: mass / known_weight for key, mass in masses.items()}}

    def _best_split(self, x, y, w, used):
        candidates = [c for i in range(x.shape[1]) if i not in used
                      and (c := self._candidate(x, y, w, i)) is not None]
        mean_pool = [c for c in candidates if self._all_high_cardinality
                     or self._cardinalities[c["feature_i"]] < .3 * self.training_rows_]
        if not mean_pool:
            return None
        average = float(np.mean([c["gain"] for c in mean_pool]))
        eligible = [c for c in candidates if c["gain"] >= average - 1e-3 and c["gain"] > 1e-12]
        if not eligible:
            return None
        return max(eligible, key=lambda c: c["gain_ratio"])

    def _grow(self, x, y, w, depth, node_id, used):
        counts = self._counts(y, w)
        prediction = self.classes_[int(np.argmax(counts))]
        node = C45Node(node_id, depth, float(w.sum()), dict(zip(self.classes_, map(float, counts))), prediction)
        node.training_errors = float(counts.sum() - counts.max())
        if np.count_nonzero(counts > 1e-10) <= 1:
            node.reason = "pure"
        elif self.max_depth is not None and depth >= self.max_depth:
            node.reason = "max_depth"
        elif w.sum() < 2 * self.min_samples_leaf - 1e-10:
            node.reason = "minimum_weight"
        else:
            split = self._best_split(x, y, w, used)
            if split is None:
                node.reason = "no_positive_gain"
                return node
            node.is_leaf = False
            node.feature, node.feature_i = split["feature"], split["feature_i"]
            node.kind, node.threshold = split["kind"], split["threshold"]
            node.information_gain, node.gain_ratio = split["gain"], split["gain_ratio"]
            node.raw_gain, node.threshold_cost = split["raw_gain"], split["threshold_cost"]
            node.branch_weights = split["branch_weights"]
            used_next = used | {node.feature_i} if node.kind == "categorical" else used
            col = x[:, node.feature_i]
            unknown = np.isnan(col)
            for branch, probability in node.branch_weights.items():
                mask = ((col <= node.threshold) if branch == 0 else (col > node.threshold)) if node.kind == "numeric" else col == branch
                child_weights = w * (mask.astype(float) + unknown * probability)
                active = child_weights > 0
                child_id = f"{node_id}.{branch}"
                if active.any():
                    node.children[branch] = self._grow(x[active], y[active], child_weights[active], depth + 1, child_id, used_next)
                else:
                    node.children[branch] = C45Node(child_id, depth + 1, 0.,
                        {label: 0. for label in self.classes_}, prediction, reason="empty_branch")
            subtree_errors = sum(child.training_errors for child in node.children.values())
            # R8's build-time collapse is separate from post-pruning: a subtree
            # that does not reduce weighted training errors adds no benefit.
            if subtree_errors >= node.training_errors - 1e-3:
                node.is_leaf, node.reason = True, "training_error_collapse"
                node.children, node.branch_weights = {}, {}
            else:
                node.training_errors = subtree_errors
        return node

    def _branch(self, row, node):
        value = row[node.feature_i]
        if np.isnan(value):
            return None
        return int(value > node.threshold) if node.kind == "numeric" else int(value)

    def _probability(self, row, node):
        if node.is_leaf:
            counts = np.array([node.class_counts[c] for c in self.classes_])
            if counts.sum() > 0:
                return counts / counts.sum()
            return np.array([float(c == node.prediction) for c in self.classes_])
        branch = self._branch(row, node)
        if branch in node.children:
            return self._probability(row, node.children[branch])
        return sum((p * self._probability(row, node.children[b]) for b, p in node.branch_weights.items() if p > 0),
                   np.zeros(len(self.classes_)))

    def predict_proba(self, X):
        if self.root is None:
            raise RuntimeError("Fit the tree first")
        values = self._encode(X)
        return np.array([self._probability(row, self.root) for row in values]).reshape(len(X), len(self.classes_))

    def predict(self, X):
        p = self.predict_proba(X)
        return np.array(self.classes_, dtype=object)[p.argmax(axis=1)]

    def reduced_error_prune(self, X_validation, y_validation):
        """Bottom-up REP. Accept only non-increasing validation error count.

        Evaluate the WHOLE validation prediction after each tentative cut.
        This also preserves the REP guarantee when missing values use several
        paths. No validation rows reaching a node -> leave it unchanged.
        """
        if self.root is None:
            raise RuntimeError("Fit the tree first")
        y = np.asarray(y_validation, dtype=object).astype(str)
        if len(X_validation) != len(y) or len(y) == 0 or not set(y).issubset(self.classes_):
            raise ValueError("A nonempty validation set with known labels is required")
        x = self._encode(X_validation)
        before = self.stats()
        visits, order = set(), []

        def visit(node, rows):
            if node.is_leaf:
                return
            if len(rows):
                visits.add(node.node_id)
            for b, child in node.children.items():
                subset = np.array([r for r in rows if self._branch(x[r], node) == b
                                   or (self._branch(x[r], node) is None and node.branch_weights[b] > 0)], dtype=int)
                visit(child, subset)
            order.append(node)

        def errors():
            return int(sum(self.classes_[int(np.argmax(self._probability(row, self.root)))] != target for row, target in zip(x, y)))

        visit(self.root, np.arange(len(x)))
        count = initial_errors = errors()
        self.pruning_log_ = []
        for node in order:
            if node.node_id not in visits:
                continue
            node.is_leaf = True
            candidate_errors = errors()
            accepted = candidate_errors <= count
            self.pruning_log_.append({"node": node.node_id, "errors_before": count,
                                     "errors_if_cut": candidate_errors, "accepted": accepted})
            if accepted:
                count = candidate_errors
                node.children, node.branch_weights = {}, {}
                node.reason = "reduced_error_pruned"
            else:
                node.is_leaf = False
        self.pruning_stats_ = {"before": before, "after": self.stats(), "pruning_rows": len(y),
                               "errors_before": initial_errors, "errors_after": count,
                               "criterion": "validation error count; ties prefer smaller tree"}
        self._refresh_importance()
        return self

    def _nodes(self):
        stack = [self.root] if self.root is not None else []
        while stack:
            node = stack.pop()
            yield node
            if not node.is_leaf:
                stack.extend(reversed(list(node.children.values())))

    def stats(self):
        nodes = list(self._nodes())
        return {"nodes": len(nodes), "leaves": sum(n.is_leaf for n in nodes),
                "depth": max((n.depth for n in nodes), default=0)}

    def _refresh_importance(self):
        raw = np.zeros(len(self.feature_names_))
        for node in self._nodes():
            if not node.is_leaf:
                raw[node.feature_i] += node.n_samples * max(0., node.information_gain)
        self.feature_importances_ = raw / raw.sum() if raw.sum() else raw

    def _rule(self, node, branch):
        if node.kind == "numeric":
            return f"{node.feature} {'<=' if branch == 0 else '>'} {node.threshold:.6g}"
        return f"{node.feature} = {self.categories_[node.feature][branch]!r}"

    def rules(self):
        output = []
        def walk(node, path):
            if node.is_leaf:
                output.append({"rules": " AND ".join(path) or "TRUE", "prediction": node.prediction,
                               "samples": node.n_samples, "class_counts": node.class_counts})
            else:
                for b, child in node.children.items():
                    walk(child, path + [self._rule(node, b)])
        if self.root:
            walk(self.root, [])
        return output

    def explain(self, row):
        frame = pd.DataFrame([dict(row)], columns=self.feature_names_)
        p = self.predict_proba(frame)[0]
        values, path, leaves = self._encode(frame)[0], [], []
        def walk(node, weight):
            if node.is_leaf:
                leaves.append({"node": node.node_id, "path_weight": weight,
                               "class_counts": node.class_counts, "training_weight": node.n_samples})
                return
            b = self._branch(values, node)
            branches = {b: 1.} if b in node.children else node.branch_weights
            for branch, probability in branches.items():
                if probability <= 0:
                    continue
                path.append({"node": node.node_id, "rule": self._rule(node, branch),
                    "feature": node.feature, "threshold": node.threshold,
                    "information_gain": node.information_gain, "gain_ratio": node.gain_ratio,
                    "training_class_counts": node.class_counts, "path_weight": weight * probability,
                    "missing_routed": b is None, "branch": str(branch)})
                walk(node.children[branch], weight * probability)
        walk(self.root, 1.)
        single = leaves[0] if len(leaves) == 1 else None
        return {"prediction": self.classes_[int(np.argmax(p))], "probabilities": dict(zip(self.classes_, map(float, p))),
                "path": path, "leaves": leaves,
                "leaf_class_counts": single["class_counts"] if single else {},
                "leaf_samples": single["training_weight"] if single else None,
                "plain_language": "Known values follow one branch; missing values combine weighted branch predictions."}
