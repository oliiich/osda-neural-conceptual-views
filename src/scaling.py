import numpy as np


def threshold_value(values, method="zero"):
    values = np.asarray(values, dtype=float)
    if method == "zero":
        return 0.0
    if method == "mean":
        return float(np.mean(values))
    if method == "median":
        return float(np.median(values))
    if method == "neuron_mean":
        if values.ndim != 2:
            raise ValueError("neuron_mean requires a 2-D matrix")
        return np.mean(values, axis=0)
    if method == "neuron_median":
        if values.ndim != 2:
            raise ValueError("neuron_median requires a 2-D matrix")
        return np.median(values, axis=0)
    raise ValueError("method must be zero, mean, median, neuron_mean, or neuron_median")


def dichotomic_scale(values, threshold=0.0, names=None):
    """Bipolar scaling: one positive and one negative attribute per input column.

    For each value x_j, positive_j is x_j > threshold and negative_j is
    x_j <= threshold. Thus every row has exactly one of each attribute pair.
    """
    values = np.asarray(values, dtype=float)
    if values.ndim != 2:
        raise ValueError("values must be a 2-D matrix")
    if names is None:
        names = [f"n{i + 1}" for i in range(values.shape[1])]
    if len(names) != values.shape[1]:
        raise ValueError("names must match the number of columns")
    threshold = np.asarray(threshold, dtype=float)
    if threshold.ndim > 1 or (threshold.ndim == 1 and threshold.shape[0] != values.shape[1]):
        raise ValueError("threshold must be a scalar or one value per input column")
    positive = values > threshold
    binary = np.concatenate([positive, ~positive], axis=1).astype(bool)
    attributes = [f"{name}>" for name in names] + [f"{name}<=" for name in names]
    return binary, attributes


def scale_object_view(O_fit, O_eval, method="zero", names=None):
    """Choose global or per-neuron thresholds from fit activations; apply to eval."""
    threshold = threshold_value(O_fit, method)
    binary, attributes = dichotomic_scale(O_eval, threshold, names)
    return binary, {"method": method, "threshold": threshold,
                    "attributes": attributes}


def scale_class_view(W, method="zero", names=None):
    threshold = threshold_value(W, method)
    binary, attributes = dichotomic_scale(W, threshold, names)
    return binary, {"method": method, "threshold": threshold,
                    "attributes": attributes}


def attribute_prevalence(binary):
    binary = np.asarray(binary, dtype=bool)
    if binary.ndim != 2:
        raise ValueError("binary must be 2-D")
    return binary.mean(axis=0)
