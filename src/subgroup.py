"""Simple, transparent subgroup discovery on original input features.

Rules use development-set median cuts and predict the black-box class. They are
descriptive associations, not causal or clinical claims.
"""
from itertools import combinations
import numpy as np


def discover_subgroups(X_fit_raw, blackbox_fit_pred, feature_names,
                       min_support_count=10, max_depth=2, top_n=100):
    X = np.asarray(X_fit_raw, dtype=float)
    y = np.asarray(blackbox_fit_pred, dtype=int)
    cuts = np.median(X, axis=0)
    conditions = []
    for j, name in enumerate(feature_names):
        conditions.append((j, "<=", float(cuts[j]), f"{name} <= {cuts[j]:.4g}"))
        conditions.append((j, ">", float(cuts[j]), f"{name} > {cuts[j]:.4g}"))

    candidates = []
    for depth in range(1, max_depth + 1):
        for conds in combinations(conditions, depth):
            if len({c[0] for c in conds}) < depth:
                continue
            mask = np.ones(len(X), dtype=bool)
            for j, op, cut, _ in conds:
                mask &= (X[:, j] <= cut) if op == "<=" else (X[:, j] > cut)
            support_count = int(mask.sum())
            if support_count < min_support_count:
                continue
            for target in (0, 1):
                positives = int(np.sum(y[mask] == target))
                confidence = positives / support_count
                prevalence = float(np.mean(y == target))
                lift = confidence / prevalence if prevalence > 0 else 0.0
                candidates.append({
                    "target_class": "Malignant" if target == 1 else "Benign",
                    "conditions": [c[3] for c in conds],
                    "depth": depth,
                    "support_count": support_count,
                    "support": support_count / len(X),
                    "confidence": confidence,
                    "lift": lift,
                })
    candidates.sort(key=lambda r: (r["lift"], r["confidence"], r["support"]), reverse=True)
    return candidates[:top_n]


def discover_with_pysubgroup(X_fit_raw, blackbox_fit_pred, feature_names,
                            result_set_size=30, depth=2, nbins=4):
    """Run BeamSearch/WRAcc subgroup discovery for both black-box classes."""
    import pandas as pd
    try:
        import pysubgroup as ps
    except ImportError:
        return [{"status": "skipped", "reason": "Optional pysubgroup dependency is not installed."}]

    frame = pd.DataFrame(np.asarray(X_fit_raw, dtype=float), columns=feature_names)
    y = np.asarray(blackbox_fit_pred, dtype=int)
    frame["nn_prediction"] = y
    selectors = ps.create_selectors(frame, nbins=nbins, ignore=["nn_prediction"])
    rows = []
    for target in (0, 1):
        target_spec = ps.BinaryTarget("nn_prediction", target)
        task = ps.SubgroupDiscoveryTask(
            data=frame,
            target=target_spec,
            search_space=selectors,
            qf=ps.WRAccQF(),
            result_set_size=result_set_size,
            depth=depth,
            min_quality=0,
        )
        result = ps.BeamSearch(beam_width=max(20, result_set_size)).execute(task)
        prevalence = float(np.mean(y == target))
        for quality, subgroup, statistics in result.results:
            mask = np.asarray(subgroup.covers(frame), dtype=bool)
            support_count = int(mask.sum())
            confidence = float(np.mean(y[mask] == target)) if support_count else 0.0
            rows.append({
                "target_class": "Malignant" if target == 1 else "Benign",
                "rule": str(subgroup),
                "quality_wracc": float(quality),
                "support_count": support_count,
                "support": support_count / len(frame),
                "confidence": confidence,
                "lift": confidence / prevalence if prevalence > 0 else 0.0,
                "depth": depth,
            })
    rows.sort(key=lambda row: row["quality_wracc"], reverse=True)
    return rows



