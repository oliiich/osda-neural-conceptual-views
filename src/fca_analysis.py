"""FCA helpers for exact CbO lattices and Duquenne-Guigues implications."""
import csv
from pathlib import Path

import numpy as np


def save_rows(rows, path):
    rows = list(rows)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        Path(path).write_text("", encoding="utf-8")
        return
    keys = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: (", ".join(map(str, value)) if isinstance(value, list) else value)
                for key, value in row.items()
            })


def concept_separation(context, extent_indices, intent_indices):
    """Kuznetsov & Makhalova (2018) concept separation index."""
    context = np.asarray(context, dtype=bool)
    extent_indices = np.asarray(list(extent_indices), dtype=int)
    intent_indices = np.asarray(list(intent_indices), dtype=int)
    extent_size, intent_size = len(extent_indices), len(intent_indices)
    if extent_size == 0 or intent_size == 0:
        return 0.0
    area = extent_size * intent_size
    row_degrees = context.sum(axis=1)
    column_degrees = context.sum(axis=0)
    denominator = (
        row_degrees[extent_indices].sum()
        + column_degrees[intent_indices].sum()
        - area
    )
    return float(area / denominator) if denominator > 0 else 0.0


def mine_fcapy_lattice(context, attribute_names):
    """Enumerate the full formal concept lattice with FCApy's exact CbO algorithm."""
    import pandas as pd
    from fcapy.context import FormalContext
    from fcapy.lattice import ConceptLattice

    matrix = np.asarray(context, dtype=bool)
    frame = pd.DataFrame(matrix, columns=attribute_names)
    frame.index = [f"object_{i}" for i in range(len(frame))]
    formal_context = FormalContext.from_pandas(frame)
    lattice = ConceptLattice.from_context(formal_context, algo="CbO")

    concepts = []
    for concept_id, concept in enumerate(lattice.elements):
        concepts.append({
            "concept_id": int(concept_id),
            "extent_indices": [int(i) for i in concept.extent_i],
            "extent_size": len(concept.extent_i),
            "intent_indices": [int(i) for i in concept.intent_i],
            "intent": list(concept.intent),
        })
    edges = [
        {"parent": int(parent), "child": int(child)}
        for parent, children in lattice.children_dict.items()
        for child in children
    ]
    return {
        "algorithm": "FCApy CbO (complete lattice)",
        "n_concepts": len(concepts),
        "concepts": concepts,
        "cover_edges": edges,
    }


def mine_duquenne_guigues_basis(context, attribute_names):
    """Enumerate closed sets and pseudo-intents in lectic order.

    Caspailleur computes each context closure. After visiting a pseudo-intent
    P, add P -> closure(P) minus P. The next candidate is closed under every
    implication already discovered. Prefix preservation gives the lectic
    successor. This includes premises with empty extent.
    """
    from bitarray import frozenbitarray
    from caspailleur.base_functions import closure
    import caspailleur as csp

    matrix = np.asarray(context, dtype=bool)
    columns = [frozenbitarray(col.tolist()) for col in matrix.T]
    width = len(columns)
    universe = (1 << width) - 1
    rules = []
    implications = []
    closed_count = 0

    def positions(mask):
        return [index for index in range(width) if mask & (1 << index)]

    def saturate(mask):
        previous = None
        while previous != mask:
            previous = mask
            for premise, conclusion in rules:
                if mask & premise == premise:
                    mask |= conclusion
        return mask

    current = 0
    while True:
        indices = positions(current)
        closed = sum(1 << int(index) for index in closure(indices, columns))
        if closed == current:
            closed_count += 1
        else:
            additional = closed & ~current
            rules.append((current, additional))
            support = int(matrix[:, indices].all(axis=1).sum())
            implications.append({
                "premise": [attribute_names[i] for i in indices],
                "conclusion": [attribute_names[i] for i in positions(additional)],
                "support_count": support,
                "support": support / len(matrix),
            })
        if current == universe:
            break
        for i in range(width):
            bit = 1 << i
            if current & bit:
                continue
            prefix_mask = ~((bit << 1) - 1)
            prefix = current & prefix_mask
            candidate = saturate(prefix | bit)
            if candidate & prefix_mask == prefix:
                current = candidate
                break
        else:
            raise RuntimeError("Lectic enumeration stopped before the full intent.")
    return {"basis": "Duquenne-Guigues", "package": "Caspailleur closure / lectic enumeration",
            "version": getattr(csp, "__version__", "unknown"), "n_closed": closed_count,
            "implications": implications}
