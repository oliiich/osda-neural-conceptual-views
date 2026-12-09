"""Select closed concepts using black-box predictions on fit only."""

import math

import numpy as np

from .fca_analysis import concept_separation, mine_fcapy_lattice


def select_fragment(
    matrix,
    attributes,
    predictions,
    diagnoses,
    min_support_fraction=0.05,
    max_intent_size=4,
    purity_threshold=0.8,
    top_n=30,
):
    lattice = mine_fcapy_lattice(matrix, attributes)
    minimum = math.ceil(len(matrix) * min_support_fraction)
    candidates = []
    for raw in lattice["concepts"]:
        extent, intent = raw["extent_indices"], raw["intent_indices"]
        if len(extent) < minimum or not 0 < len(intent) <= max_intent_size:
            continue
        counts = np.bincount(predictions[extent], minlength=2)
        purity = float(counts.max() / len(extent))
        candidates.append(
            dict(
                raw,
                support_count=len(extent),
                support=len(extent) / len(matrix),
                intent_size=len(intent),
                fit_purity=purity,
                purity_nn_fit=purity,
                purity_true_fit=float(
                    np.bincount(diagnoses[extent]).max() / len(extent)
                ),
                majority_class_fit=int(counts.argmax()),
                separation=concept_separation(matrix, extent, intent),
            )
        )
    ranked = sorted(
        candidates,
        key=lambda c: (
            -c["separation"],
            -c["support_count"],
            c["intent_size"],
            sorted(c["intent"]),
        ),
    )
    eligible = [c for c in ranked if c["purity_nn_fit"] >= purity_threshold]
    selected = eligible[:top_n]
    ids = {c["concept_id"] for c in selected}
    counts = {
        "full_lattice_size": lattice["n_concepts"],
        "min_support_count": minimum,
        "n_after_support_and_intent_filters": len(ranked),
        "n_pure": sum(c["purity_nn_fit"] == 1 for c in eligible),
        "n_weak_only": sum(c["purity_nn_fit"] < 1 for c in eligible),
        "n_after_purity_filter": len(eligible),
        "n_selected_concepts": len(selected),
    }
    fragment = {
        "algorithm": lattice["algorithm"],
        "full_lattice_size": lattice["n_concepts"],
        "concepts": selected,
        "cover_edges": [
            e
            for e in lattice["cover_edges"]
            if e["parent"] in ids and e["child"] in ids
        ],
    }
    return fragment, counts, [c for c in eligible if c["purity_nn_fit"] == 1][:top_n]


def evaluate_fragment(matrix, predictions, concepts):
    covered = np.zeros(len(matrix), dtype=bool)
    rows = []
    for concept in concepts:
        hit = matrix[:, concept["intent_indices"]].all(axis=1)
        covered |= hit
        expected = concept["majority_class_fit"]
        rows.append(
            {
                "intent": concept["intent"],
                "extent_size_eval": int(hit.sum()),
                "majority_class_fit": expected,
                "purity_nn_fit": concept["purity_nn_fit"],
                "fixed_class_agreement": float((predictions[hit] == expected).mean())
                if hit.any()
                else None,
            }
        )
    return rows, float(covered.mean())
