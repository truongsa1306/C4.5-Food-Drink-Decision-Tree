"""Five declared post-pruning families on the SAME C4.5 induction tree.

REP: existing held-out error-count implementation on C45Tree.
PEP: top-down continuity correction + one standard error (Quinlan 1987).
EBP: C4.5 R8 error estimate, bottom-up replacement AND subtree raising.
CCP: weakest-link misclassification-risk path, selected on inner validation;
     applied to a C4.5 tree, not claimed to be sklearn/CART's Gini-risk path.
MEP: bottom-up m-estimate with a uniform class prior (m=K gives Laplace).
"""
from __future__ import annotations
import copy
import math
import numpy as np


def leaf_error(node):
    return max(0., node.n_samples - max(node.class_counts.values(), default=0.))


def leaves(node):
    if node.is_leaf:
        return [node]
    return [leaf for child in node.children.values() for leaf in leaves(child)]


def cut(node, reason):
    node.is_leaf, node.reason = True, reason
    node.children, node.branch_weights = {}, {}
    node.training_errors = leaf_error(node)


def finish(model, name, log, parameters):
    # Raising changes depth and may otherwise leave duplicate node identifiers.
    def number(node, depth, node_id):
        node.depth, node.node_id = depth, node_id
        if not node.is_leaf:
            for key, child in node.children.items():
                number(child, depth + 1, f"{node_id}.{key}")
    number(model.root, 0, "N0")
    model._refresh_importance()
    model.pruning_method_ = name
    model.pruning_parameters_ = parameters
    model.pruning_log_ = log
    return model


def pessimistic_error_prune(model):
    """PEP top-down: E_leaf+.5 <= E_subtree+.5*L + SE_count."""
    log = []
    def visit(node):
        if node.is_leaf or node.n_samples <= 0:
            return
        terminal = [leaf for leaf in leaves(node) if leaf.n_samples > 0]
        adjusted_tree = sum(leaf_error(leaf) for leaf in terminal) + .5 * len(terminal)
        adjusted_leaf = leaf_error(node) + .5
        q = min(1., max(0., adjusted_tree / node.n_samples))
        standard_error = math.sqrt(node.n_samples * q * (1 - q))
        accepted = adjusted_leaf <= adjusted_tree + standard_error + 1e-12
        log.append({"node": node.node_id, "N": node.n_samples, "leaf_count": len(terminal),
                    "adjusted_subtree_errors": adjusted_tree, "adjusted_leaf_errors": adjusted_leaf,
                    "standard_error_count": standard_error, "accepted": accepted})
        if accepted:
            cut(node, "pessimistic_error_pruned")
        else:
            for child in node.children.values():
                visit(child)
    visit(model.root)
    return finish(model, "PEP", log, {"continuity_correction": .5, "standard_errors": 1})


def minimum_error_prune(model, m=None):
    """MEP: leaf error probability 1-(max_count+m/K)/(N+m), weighted by N."""
    classes = len(model.classes_)
    m = float(classes if m is None else m)
    if m <= 0:
        raise ValueError("m must be positive")
    log = []
    def visit(node):
        estimate = node.n_samples * (leaf_error(node) + m * (1 - 1/classes)) / (node.n_samples + m)
        if node.is_leaf:
            return estimate
        subtree = sum(visit(child) for child in node.children.values())
        accepted = estimate <= subtree + 1e-12
        log.append({"node": node.node_id, "N": node.n_samples, "m": m,
                    "raw_leaf_errors": leaf_error(node), "K": classes,
                    "leaf_expected_errors": estimate, "subtree_expected_errors": subtree, "accepted": accepted})
        if accepted:
            cut(node, "minimum_error_pruned")
        return estimate if accepted else subtree
    visit(model.root)
    return finish(model, "MEP", log, {"m": m, "prior": "uniform", "K": classes})


def c45_error_estimate(n, errors, confidence_factor=.25):
    """Estimated total errors using R8's AddErrs equations/coefficient table.

    CF is a tail factor, NOT a statement that the model is CF percent accurate.
    Special cases for zero/fractional errors and near-total errors matter.
    Bounds guard fractional tiny-node roundoff; this is not an exact CI claim.
    """
    if not 0 < confidence_factor <= .5:
        raise ValueError("confidence_factor must be in (0, .5]")
    n, errors = float(n), float(errors)
    if n < 0 or errors < 0 or errors > n + 1e-8:
        raise ValueError("Require 0 <= errors <= n")
    if n == 0:
        return 0.
    z = float(np.interp(confidence_factor, [0, .001, .005, .01, .05, .1, .2, .4, 1.],
                       [4., 3.09, 2.58, 2.33, 1.65, 1.28, .84, .25, 0.]))
    def additional(e):
        zero = n * (1 - math.exp(math.log(confidence_factor)/n))
        if e < 1e-6:
            return zero
        if e < .9999:
            return zero + e * (additional(1.) - zero)
        if e + .5 >= n:
            return .67 * (n - e)
        z2, adjusted = z*z, e + .5
        upper = (adjusted + z2/2 + math.sqrt(z2*(adjusted*(1-adjusted/n) + z2/4))) / (n+z2)
        return n*upper - e
    return min(n, max(errors, errors + additional(errors)))


def error_based_prune(model, X_grow, y_grow, confidence_factor=.25, subtree_raising=True):
    """C4.5 EBP: evaluate replacement/raising on ALL training rows at the node.

    Raising redistributes those rows through the promoted structure and updates
    every affected count, prediction and branch weight. It does not merely
    attach a child trained on a different subset. Only training data are used.
    """
    c45_error_estimate(1, 0, confidence_factor)
    values = model._encode(X_grow)
    labels = np.asarray(y_grow, dtype=object).astype(str)
    if len(values) != len(labels) or not set(labels).issubset(model.classes_):
        raise ValueError("Training data/labels must match the fitted model")
    y = np.array([model.classes_.index(v) for v in labels])
    log = []

    def estimate(node, x, targets, weights, update):
        counts = np.bincount(targets, weights=weights, minlength=len(model.classes_))
        n = float(weights.sum())
        old = model.classes_.index(node.prediction)
        best = old if counts[old] >= counts.max() - 1e-12 else int(np.argmax(counts))
        leaf_estimate = c45_error_estimate(n, n - counts[best], confidence_factor)
        if update:
            node.n_samples = n
            node.class_counts = dict(zip(model.classes_, map(float, counts)))
            node.prediction = model.classes_[best]
            node.training_errors = float(n - counts[best])
        if node.is_leaf or n <= 1e-12:
            return leaf_estimate
        col = x[:, node.feature_i]
        unknown = np.isnan(col)
        masks = {b: ((col <= node.threshold) if b == 0 else (col > node.threshold))
                 if node.kind == "numeric" else col == b for b in node.children}
        known = {b: float(weights[mask].sum()) for b, mask in masks.items()}
        total_known = sum(known.values())
        proportions = {b: mass/total_known for b, mass in known.items()} if total_known else node.branch_weights.copy()
        if update:
            node.branch_weights = proportions
        subtree_estimate = 0.
        for b, child in list(node.children.items()):
            child_weights = weights * (masks[b] + unknown * proportions[b])
            active = child_weights > 0
            subtree_estimate += estimate(child, x[active], targets[active], child_weights[active], update)
        if not update:
            return subtree_estimate
        largest = max(node.children, key=lambda b: (known[b], b))
        raised = estimate(node.children[largest], x, targets, weights, False) if subtree_raising else math.inf
        action = "keep"
        if leaf_estimate <= min(raised, subtree_estimate) + .1:
            action = "leaf"
        elif subtree_raising and raised <= subtree_estimate + .1:
            action = "raise"
        log.append({"node": node.node_id, "N": n, "raw_leaf_errors": float(n-counts[best]),
            "estimated_leaf_errors": leaf_estimate, "estimated_subtree_errors": subtree_estimate,
            "estimated_raised_errors": raised if math.isfinite(raised) else None,
            "largest_branch": largest, "action": action, "confidence_factor": confidence_factor})
        if action == "leaf":
            cut(node, "error_based_pruned")
            return leaf_estimate
        if action == "raise":
            promoted = node.children[largest]
            result = estimate(promoted, x, targets, weights, True)
            node.__dict__.update(copy.deepcopy(promoted.__dict__))
            return result
        return subtree_estimate

    estimate(model.root, values, y, np.ones(len(y)), True)
    return finish(model, "EBP", log, {"confidence_factor": confidence_factor, "subtree_raising": subtree_raising,
                                      "estimator": "Quinlan C4.5 R8 AddErrs"})


def cost_complexity_path(model):
    """Return weakest-link subtrees with alpha=(R(leaf)-R(subtree))/(L-1)."""
    tree = copy.deepcopy(model)
    n = tree.root.n_samples
    if n <= 0:
        raise ValueError("Tree must have positive training weight")
    snapshots = [(0., copy.deepcopy(tree))]
    log = []
    while not tree.root.is_leaf:
        candidates = []
        for node in tree._nodes():
            if not node.is_leaf:
                terminal = leaves(node)
                risk = sum(leaf_error(leaf) for leaf in terminal) / n
                alpha = (leaf_error(node)/n - risk) / (len(terminal)-1)
                candidates.append((max(0., alpha), node))
        weakest = min(alpha for alpha, _ in candidates)
        ids = {node.node_id for alpha, node in candidates if abs(alpha-weakest) <= 1e-12}
        def prune(node):
            if node.node_id in ids:
                terminal = leaves(node)
                log.append({"node": node.node_id, "alpha": weakest, "leaf_training_errors": leaf_error(node),
                    "subtree_training_errors": sum(leaf_error(leaf) for leaf in terminal),
                    "subtree_leaves": len(terminal), "root_training_rows": n})
                cut(node, "cost_complexity_pruned")
            elif not node.is_leaf:
                for child in node.children.values():
                    prune(child)
        prune(tree.root)
        finish(tree, "CCP", copy.deepcopy(log), {"alpha": weakest, "risk": "training misclassification rate"})
        snapshots.append((weakest, copy.deepcopy(tree)))
    return snapshots
