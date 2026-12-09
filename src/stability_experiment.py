"""One-factor perturbations of the Tanh-zero object context."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import linear_sum_assignment

from .concept_selection import evaluate_fragment, select_fragment
from .pipeline import _predict
from .scaling import dichotomic_scale
from .train import train_one
from .views import extract_class_view, extract_object_view


def jaccard(left, right):
    return len(left & right) / len(left | right) if left or right else 1.0


def run_stability(data, reference, output_dir):
    out = Path(output_dir)
    names = [f"neuron_{i + 1}" for i in range(16)]
    n = len(data.X_fit)
    ref_fit = extract_object_view(reference, data.X_fit)
    runs, alignments = [], []

    def measure(model, axis, value, delta=0.0, positions=None, mapping=None):
        fit = extract_object_view(model, data.X_fit)
        test = extract_object_view(model, data.X_test)
        matrix, attrs = dichotomic_scale(fit, delta, names)
        evaluation, _ = dichotomic_scale(test, delta, names)
        indices = np.arange(n) if positions is None else positions
        fragment, counts, _ = select_fragment(
            matrix[indices],
            attrs,
            _predict(model, data.X_fit)[indices],
            data.y_fit[indices],
        )
        concepts = fragment["concepts"]
        intents = {
            frozenset(mapping[a] if mapping else a for a in c["intent"])
            for c in concepts
        }
        preds = _predict(model, data.X_test)
        _, coverage = evaluate_fragment(evaluation, preds, concepts)
        weights, _ = extract_class_view(model)
        proto, _ = dichotomic_scale(weights, 0, names)
        fidelity = float(
            ((evaluation[:, None] != proto).sum(axis=2).argmin(axis=1) == preds).mean()
        )
        extents = [
            frozenset(np.flatnonzero(evaluation[:, c["intent_indices"]].all(axis=1)))
            for c in concepts
        ]
        return (
            {
                "axis": axis,
                "value": value,
                "fidelity": fidelity,
                "accuracy": float((preds == data.y_test).mean()),
                "coverage": coverage,
                "unique_fit_objects": len(set(indices)),
                "lattice_size": counts["full_lattice_size"],
                "selected": len(concepts),
            },
            intents,
            extents,
        )

    base, baseline, base_extents = measure(reference, "reference", 42)

    def record(result):
        row, intents, extents = result
        scores = np.array([[jaccard(a, b) for b in extents] for a in base_extents])
        extent_score = 0.0
        if scores.size:
            i, j = linear_sum_assignment(-scores)
            extent_score = scores[i, j].sum() / max(len(base_extents), len(extents))
        runs.append(
            dict(
                row,
                intent_jaccard=jaccard(baseline, intents),
                matched_test_extent_jaccard=extent_score,
                delta_fidelity=row["fidelity"] - base["fidelity"],
            )
        )

    for delta in [-0.1, -0.05, 0.0, 0.05, 0.1]:
        record(
            (dict(base, axis="threshold", value=0.0), baseline, base_extents)
            if delta == 0
            else measure(reference, "threshold", delta, delta)
        )
    for seed in range(20):
        indices = np.random.default_rng(seed).integers(n, size=n)
        record(measure(reference, "bootstrap", seed, positions=indices))
    record((dict(base, axis="training"), baseline, base_extents))
    for seed in range(43, 47):
        model, history = train_one("tanh", data, seed=seed)
        torch.save(
            {
                "state_dict": model.state_dict(),
                "activation": "tanh",
                "seed": seed,
                "best_epoch": history["best_epoch"],
            },
            out.parent / "models" / f"mlp_tanh_seed{seed}.pt",
        )
        fit = extract_object_view(model, data.X_fit)
        corr = np.nan_to_num(np.corrcoef(ref_fit.T, fit.T)[:16, 16:])
        refs, others = linear_sum_assignment(-np.abs(corr))
        mapping = {}
        for ref, other in zip(refs, others):
            flip = corr[ref, other] < 0
            zero_count = int((fit[:, other] == 0).sum())
            if flip and zero_count:
                raise ValueError(
                    "A sign-flipped unit has exact zero activations; inspect boundary ties."
                )
            for suffix in (">", "<="):
                mapped = ("<=" if suffix == ">" else ">") if flip else suffix
                mapping[names[other] + suffix] = names[ref] + mapped
            alignments.append(
                {
                    "seed": seed,
                    "unit": names[other],
                    "reference": names[ref],
                    "correlation": corr[ref, other],
                    "sign_flipped": flip,
                    "zero_count": zero_count,
                }
            )
        record(measure(model, "training", seed, mapping=mapping))
    table = pd.DataFrame(runs)
    table.to_csv(out / "stability_runs.csv", index=False)
    pd.DataFrame(alignments).to_csv(out / "stability_neuron_alignment.csv", index=False)
    return table
