import numpy as np
import torch


def extract_object_view(model, X, batch_size=256):
    """Return final hidden activations O with shape (n_samples, 16)."""
    device = next(model.parameters()).device
    chunks = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            xb = torch.as_tensor(X[start:start + batch_size], dtype=torch.float32, device=device)
            _, activations = model(xb, return_object_view=True)
            chunks.append(activations.cpu().numpy())
    return np.concatenate(chunks, axis=0)


def extract_class_view(model):
    """Return output-layer weights W (n_classes, n_last_hidden) and bias."""
    weight = model.output.weight.detach().cpu().numpy().copy()
    bias = model.output.bias.detach().cpu().numpy().copy()
    return weight, bias


def verify_logit_reconstruction(model, X, atol=1e-5):
    """Check logits = O @ W.T + b before running any view analysis."""
    O = extract_object_view(model, X)
    W, b = extract_class_view(model)
    reconstructed = O @ W.T + b
    device = next(model.parameters()).device
    with torch.no_grad():
        logits = model(torch.as_tensor(X, dtype=torch.float32, device=device)).cpu().numpy()
    max_error = float(np.max(np.abs(reconstructed - logits)))
    if not np.allclose(reconstructed, logits, atol=atol, rtol=1e-5):
        raise AssertionError(f"View reconstruction failed; max absolute error={max_error:.3g}")
    return {"max_absolute_error": max_error, "O_shape": O.shape, "W_shape": W.shape}


def nearest_class_view_prediction(O, W, metric="euclidean"):
    """Classify each object by its nearest class row in the shared 16-D view."""
    O = np.asarray(O, dtype=float)
    W = np.asarray(W, dtype=float)
    if metric == "euclidean":
        distances = np.linalg.norm(O[:, None, :] - W[None, :, :], axis=2)
    elif metric == "cosine":
        o_norm = np.linalg.norm(O, axis=1, keepdims=True)
        w_norm = np.linalg.norm(W, axis=1, keepdims=True)
        denom = np.maximum(o_norm, 1e-12) * np.maximum(w_norm.T, 1e-12)
        similarities = (O @ W.T) / denom
        distances = 1.0 - similarities
    else:
        raise ValueError("metric must be euclidean or cosine")
    return distances.argmin(axis=1)
