"""LIME local explanations for two held-out examples per trained MLP."""
import numpy as np
import torch
from lime.lime_tabular import LimeTabularExplainer


def explain_two_test_examples(model, data, feature_names, activation, seed=42,
                              num_samples=1000, num_features=8, positions=None):
    """Explain one held-out example per predicted class using original units."""
    X_fit_raw = data.scaler.inverse_transform(data.X_fit)
    X_test_raw = data.scaler.inverse_transform(data.X_test)
    device = next(model.parameters()).device

    def predict_proba(raw_rows):
        scaled = data.scaler.transform(np.asarray(raw_rows, dtype=float))
        with torch.no_grad():
            logits = model(torch.as_tensor(scaled, dtype=torch.float32, device=device))
            return torch.softmax(logits, dim=1).cpu().numpy()

    predictions = predict_proba(X_test_raw)
    predicted_classes = predictions.argmax(axis=1)
    selected = []
    for label in (0, 1):
        matches = np.flatnonzero(predicted_classes == label)
        if len(matches):
            selected.append(int(matches[0]))
    if not selected:
        selected = [0]

    if positions is not None:
        selected = list(positions)

    explainer = LimeTabularExplainer(
        training_data=X_fit_raw,
        feature_names=feature_names,
        class_names=["Benign", "Malignant"],
        mode="classification",
        discretize_continuous=True,
        random_state=seed,
    )
    rows = []
    for position in selected:
        predicted = int(predicted_classes[position])
        explanation = explainer.explain_instance(
            X_test_raw[position], predict_proba,
            labels=(predicted,), num_features=num_features, num_samples=num_samples,
        )
        for rank, (condition, weight) in enumerate(explanation.as_list(label=predicted), 1):
            rows.append({
                "activation": activation,
                "test_position": position,
                "true_label": int(data.y_test[position]),
                "blackbox_prediction": predicted,
                "class_name": "Malignant" if predicted == 1 else "Benign",
                "predicted_probability": float(predictions[position, predicted]),
                "rank": rank,
                "feature_condition": condition,
                "lime_weight": float(weight),
            })
    return rows
