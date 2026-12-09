import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, recall_score)


def classification_metrics(y_true, y_pred):
    """Target-label model metrics. Positive class 1 is malignant (M)."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "malignant_recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }


def fidelity_metrics(blackbox_pred, surrogate_pred, y_true=None):
    """Agreement with black-box predictions, optionally stratified by true class."""
    blackbox_pred = np.asarray(blackbox_pred)
    surrogate_pred = np.asarray(surrogate_pred)
    correct = blackbox_pred == surrogate_pred
    result = {"fidelity_weighted": float(correct.mean())}
    if y_true is not None:
        y_true = np.asarray(y_true)
        result["fidelity_benign"] = float(correct[y_true == 0].mean()) if np.any(y_true == 0) else None
        result["fidelity_malignant"] = float(correct[y_true == 1].mean()) if np.any(y_true == 1) else None
        class_scores = [result["fidelity_benign"], result["fidelity_malignant"]]
        available = [v for v in class_scores if v is not None]
        result["fidelity_unweighted"] = float(np.mean(available)) if available else 0.0
    return result


def class_separation(W_binary):
    """Fraction of pairs of class rows that have distinct symbolic descriptions."""
    W_binary = np.asarray(W_binary, dtype=bool)
    n_classes = len(W_binary)
    if n_classes < 2:
        return 1.0
    pairs = [(i, j) for i in range(n_classes) for j in range(i + 1, n_classes)]
    return float(np.mean([not np.array_equal(W_binary[i], W_binary[j]) for i, j in pairs]))


def compactness_summary(intents):
    sizes = [len(intent) for intent in intents]
    return {"n_concepts": len(intents),
            "mean_intent_size": float(np.mean(sizes)) if sizes else 0.0,
            "max_intent_size": int(max(sizes)) if sizes else 0}


def concept_quality_on_eval(context, attribute_names, concepts, y_eval,
                             selected_fit_concepts=None, purity_threshold=0.8):
    """Evaluate selected fit-derived intents on an evaluation context.

    Concepts are generated from fit data. Selection is by fit purity; this
    function reports purity and coverage on held-out evaluation labels.
    """
    context = np.asarray(context, dtype=bool)
    y_eval = np.asarray(y_eval)
    name_to_idx = {name: i for i, name in enumerate(attribute_names)}
    selected = selected_fit_concepts
    if selected is None:
        selected = [c for c in concepts if c.get("fit_purity", 0) >= purity_threshold
                    and c.get("intent")]
    scored, covered = [], np.zeros(len(context), dtype=bool)
    for concept in selected:
        intent_names = concept.get("intent", [])
        indices = [name_to_idx[n] for n in intent_names if n in name_to_idx]
        mask = np.all(context[:, indices], axis=1) if indices else np.ones(len(context), dtype=bool)
        covered |= mask
        labels, counts = np.unique(y_eval[mask], return_counts=True) if mask.any() else ([], [])
        purity = float(counts.max() / counts.sum()) if len(counts) else 0.0
        scored.append({"intent": intent_names, "extent_size_eval": int(mask.sum()),
                       "purity_eval": purity,
                       "majority_class_eval": int(labels[np.argmax(counts)]) if len(counts) else None,
                       "selected_by_fit_purity": concept.get("fit_purity")})
    return scored, float(covered.mean()) if len(covered) else 0.0

