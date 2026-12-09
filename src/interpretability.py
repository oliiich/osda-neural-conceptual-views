"""Utilities for background contexts and concept-level interpretation."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def build_sample_background_context(data, neuron_context_fit, neuron_context_test,
                                    output_dir, quantiles=(0.40, 0.60)):
    """Build aligned fit/test sample contexts from input features and neurons.

    Each row is one object. The context attributes combine interpretable
    Low/High input-feature conditions with the 32 dichotomically scaled
    attributes of the last-hidden-layer neurons. Feature cutoffs are learned
    on fit only, then applied unchanged to test.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    neuron_context_fit = np.asarray(neuron_context_fit, dtype=bool)
    neuron_context_test = np.asarray(neuron_context_test, dtype=bool)
    if neuron_context_fit.shape != (len(data.X_fit), 32):
        raise ValueError(f"Expected fit neuron context shape {(len(data.X_fit), 32)}, got {neuron_context_fit.shape}")
    if neuron_context_test.shape != (len(data.X_test), 32):
        raise ValueError(f"Expected test neuron context shape {(len(data.X_test), 32)}, got {neuron_context_test.shape}")

    raw_fit = pd.DataFrame(
        data.scaler.inverse_transform(data.X_fit), columns=data.feature_names
    )
    raw_test = pd.DataFrame(
        data.scaler.inverse_transform(data.X_test), columns=data.feature_names
    )
    q_low, q_high = quantiles
    feature_attrs_fit = pd.DataFrame(index=np.arange(len(data.X_fit)))
    feature_attrs_test = pd.DataFrame(index=np.arange(len(data.X_test)))
    threshold_rows = []
    for feature in data.feature_names:
        lo = float(raw_fit[feature].quantile(q_low))
        hi = float(raw_fit[feature].quantile(q_high))
        feature_attrs_fit[f"Low({feature})"] = raw_fit[feature].to_numpy() <= lo
        feature_attrs_fit[f"High({feature})"] = raw_fit[feature].to_numpy() > hi
        feature_attrs_test[f"Low({feature})"] = raw_test[feature].to_numpy() <= lo
        feature_attrs_test[f"High({feature})"] = raw_test[feature].to_numpy() > hi
        threshold_rows.append({"feature": feature, "low_quantile": q_low,
                               "low_threshold_fit": lo, "high_quantile": q_high,
                               "high_threshold_fit": hi})

    n_neurons = neuron_context_fit.shape[1] // 2
    neuron_attributes = ([f"neuron_{i+1}>" for i in range(n_neurons)] +
                        [f"neuron_{i+1}<=" for i in range(n_neurons)])
    neuron_fit_df = pd.DataFrame(neuron_context_fit, columns=neuron_attributes)
    neuron_test_df = pd.DataFrame(neuron_context_test, columns=neuron_attributes)
    fit_context = pd.concat([feature_attrs_fit, neuron_fit_df], axis=1).astype(bool)
    test_context = pd.concat([feature_attrs_test, neuron_test_df], axis=1).astype(bool)

    labels = {0: "Benign", 1: "Malignant"}
    fit_metadata = pd.DataFrame({
        "sample_index": np.asarray(data.fit_index, dtype=int),
        "true_diagnosis": [labels[int(y)] for y in data.y_fit],
    })
    test_metadata = pd.DataFrame({
        "sample_index": np.asarray(data.test_index, dtype=int),
        "true_diagnosis": [labels[int(y)] for y in data.y_test],
    })

    fit_context.to_csv(output_dir / "sample_background_context_fit.csv", index=False)
    test_context.to_csv(output_dir / "sample_background_context_test.csv", index=False)
    fit_metadata.to_csv(output_dir / "sample_background_metadata_fit.csv", index=False)
    test_metadata.to_csv(output_dir / "sample_background_metadata_test.csv", index=False)
    pd.DataFrame(threshold_rows).to_csv(
        output_dir / "background_feature_thresholds_fit.csv", index=False
    )

    return {
        "fit_context": fit_context,
        "test_context": test_context,
        "fit_metadata": fit_metadata,
        "test_metadata": test_metadata,
        "thresholds": pd.DataFrame(threshold_rows),
        "n_feature_attributes": feature_attrs_fit.shape[1],
        "n_neuron_attributes": neuron_fit_df.shape[1],
    }


def concept_class_associations(data, model, concepts, output_csv=None):
    """Compute fit-set NN-prediction proportions for each concept extent.

    These proportions describe concept-to-class association; they are not the
    model's output-layer weights or calibrated probabilities.
    """
    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        logits = model(torch.as_tensor(data.X_fit, dtype=torch.float32, device=device))
        pred = logits.argmax(dim=1).cpu().numpy()
    rows = []
    for concept in concepts:
        extent = np.asarray(concept["extent_indices"], dtype=int)
        extent = extent[(extent >= 0) & (extent < len(pred))]
        if not len(extent):
            continue
        counts = np.bincount(pred[extent], minlength=2)
        rows.append({
            "concept_id": concept.get("concept_id"),
            "intent": ", ".join(concept.get("intent", [])),
            "support_count_fit": len(extent),
            "support_fraction_fit": len(extent) / len(data.X_fit),
            "nn_pred_benign_count": int(counts[0]),
            "nn_pred_malignant_count": int(counts[1]),
            "p_benign_given_concept_fit": float(counts[0] / len(extent)),
            "p_malignant_given_concept_fit": float(counts[1] / len(extent)),
            "dominant_nn_prediction": "Benign" if counts[0] >= counts[1] else "Malignant",
            "purity_wrt_nn_prediction_fit": float(counts.max() / len(extent)),
            "fit_purity_wrt_true_diagnosis": concept.get("purity_true_fit"),
            "separation": concept.get("separation"),
        })
    result = pd.DataFrame(rows)
    if output_csv is not None:
        Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(output_csv, index=False)
    return result


def discover_aligned_subgroup_rules(fit_context, test_context,
                                    feature_attributes, neuron_attributes,
                                    min_support_count=19, max_depth=2,
                                    beam_width=25, top_n_per_target=3,
                                    output_dir=None,
                                    class_predictions_fit=None,
                                    class_predictions_test=None):
    """Discover feature<->neuron and feature->MLP-class rules.

    Rules are selected on fit objects only. Test support and confidence are
    calculated afterward for the selected fit rules.
    """
    import json
    import pysubgroup as ps

    fit = pd.DataFrame(fit_context).astype(bool).reset_index(drop=True)
    test = pd.DataFrame(test_context).astype(bool).reset_index(drop=True)
    if list(fit.columns) != list(test.columns):
        raise ValueError("Fit and test contexts must have identical columns.")
    if min_support_count > len(fit):
        raise ValueError("min_support_count exceeds the number of fit objects.")

    def search_direction(source_attributes, target_attributes, direction):
        rows = []
        for target_attribute in target_attributes:
            search_space = [
                ps.EqualitySelector(attribute, True)
                for attribute in source_attributes
                if attribute != target_attribute
            ]
            task = ps.SubgroupDiscoveryTask(
                data=fit,
                target=ps.BinaryTarget(target_attribute, True),
                search_space=search_space,
                qf=ps.WRAccQF(),
                result_set_size=top_n_per_target,
                depth=max_depth,
                min_quality=0,
                constraints=[ps.MinSupportConstraint(min_support_count)],
            )
            result = ps.BeamSearch(beam_width=beam_width).execute(task)
            for quality, subgroup, _statistics in result.results:
                fit_mask = np.asarray(subgroup.covers(fit), dtype=bool)
                test_mask = np.asarray(subgroup.covers(test), dtype=bool)
                antecedent = [
                    selector.attribute_name for selector in subgroup._selectors
                ]
                fit_n = int(fit_mask.sum())
                test_n = int(test_mask.sum())
                fit_joint = int(np.sum(fit_mask & fit[target_attribute].to_numpy()))
                test_joint = int(np.sum(test_mask & test[target_attribute].to_numpy()))
                rows.append({
                    "direction": direction,
                    "antecedent_attributes": antecedent,
                    "antecedent": " AND ".join(antecedent),
                    "consequent_attribute": target_attribute,
                    "rule": f"{' AND '.join(antecedent)} -> {target_attribute}",
                    "depth": len(antecedent),
                    "quality_wracc_fit": float(quality),
                    "fit_antecedent_count": fit_n,
                    "fit_antecedent_coverage": fit_n / len(fit),
                    "fit_support_count": fit_joint,
                    "fit_support": fit_joint / len(fit),
                    "fit_confidence": fit_joint / fit_n if fit_n else 0.0,
                    "test_antecedent_count": test_n,
                    "test_antecedent_coverage": test_n / len(test) if len(test) else 0.0,
                    "test_support_count": test_joint,
                    "test_support": test_joint / len(test) if len(test) else 0.0,
                    "test_confidence": test_joint / test_n if test_n else None,
                })
        rows.sort(key=lambda row: (
            row["quality_wracc_fit"], row["fit_confidence"], row["fit_support"]
        ), reverse=True)
        return pd.DataFrame(rows)

    feature_to_neuron = search_direction(
        feature_attributes, neuron_attributes, "feature_to_neuron"
    )
    neuron_to_feature = search_direction(
        neuron_attributes, feature_attributes, "neuron_to_feature"
    )
    feature_to_class = pd.DataFrame()
    if class_predictions_fit is not None and class_predictions_test is not None:
        class_predictions_fit = np.asarray(class_predictions_fit, dtype=int)
        class_predictions_test = np.asarray(class_predictions_test, dtype=int)
        if len(class_predictions_fit) != len(fit) or len(class_predictions_test) != len(test):
            raise ValueError("MLP prediction arrays must align with fit/test contexts.")
        for label, class_name in ((0, "Benign"), (1, "Malignant")):
            target_name = f"nn_pred_{class_name}"
            fit[target_name] = class_predictions_fit == label
            test[target_name] = class_predictions_test == label
        feature_to_class = search_direction(
            feature_attributes,
            ["nn_pred_Benign", "nn_pred_Malignant"],
            "feature_to_nn_class",
        )
    settings = {
        "package": "pysubgroup",
        "quality_function": "WRAccQF",
        "search_algorithm": "BeamSearch",
        "min_antecedent_support_count_fit": int(min_support_count),
        "max_depth": int(max_depth),
        "beam_width": int(beam_width),
        "top_n_per_target": int(top_n_per_target),
        "target_types": ["hidden_neuron_state", "MLP_predicted_class"],
        "selection_split": "fit",
        "evaluation_split": "test",
    }
    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        feature_to_neuron.to_csv(
            output_dir / "subgroup_rules_feature_to_neuron_tanh_zero.csv", index=False
        )
        neuron_to_feature.to_csv(
            output_dir / "subgroup_rules_neuron_to_feature_tanh_zero.csv", index=False
        )
        if len(feature_to_class):
            feature_to_class.to_csv(
                output_dir / "subgroup_rules_feature_to_mlp_class_tanh_zero.csv", index=False
            )
        (output_dir / "subgroup_discovery_settings_tanh_zero.json").write_text(
            json.dumps(settings, indent=2), encoding="utf-8"
        )
    return {
        "feature_to_neuron": feature_to_neuron,
        "neuron_to_feature": neuron_to_feature,
        "feature_to_class": feature_to_class,
        "settings": settings,
    }


def summarize_neuron_concepts(model, concepts, concept_associations,
                              top_n_neurons=5, output_dir=None, data=None):
    """Pair high-output-weight neurons with their best matching selected concept."""
    from .views import extract_class_view

    W, _bias = extract_class_view(model)
    importance = np.max(np.abs(W), axis=0)
    contrast = np.abs(W[1] - W[0])
    order = np.argsort(importance)[::-1][:top_n_neurons]
    neuron_rows = []
    for index in order:
        neuron_rows.append({
            "neuron": f"neuron_{index+1}",
            "benign_output_weight": float(W[0, index]),
            "malignant_output_weight": float(W[1, index]),
            "largest_absolute_output_weight": float(importance[index]),
            "absolute_logit_weight_difference": float(contrast[index]),
        })
    top_neurons = pd.DataFrame(neuron_rows)

    association_by_id = {
        int(row["concept_id"]): row
        for _, row in concept_associations.iterrows()
    }
    interpretation_rows = []
    extent_rows = []
    fit_predictions = None
    if data is not None:
        device = next(model.parameters()).device
        model.eval()
        with torch.no_grad():
            fit_tensor = torch.as_tensor(data.X_fit, dtype=torch.float32, device=device)
            fit_predictions = model(fit_tensor).argmax(dim=1).cpu().numpy()
    for neuron_row in neuron_rows:
        neuron = neuron_row["neuron"]
        matching = [
            concept for concept in concepts
            if any(attr in {neuron + ">", neuron + "<="} for attr in concept.get("intent", []))
        ]
        matching.sort(key=lambda concept: (
            association_by_id.get(int(concept["concept_id"]), {}).get(
                "purity_wrt_nn_prediction_fit", 0.0
            ),
            concept.get("support_count", concept.get("extent_size", 0)),
            concept.get("separation", 0.0),
        ), reverse=True)
        concept = matching[0] if matching else None
        assoc = association_by_id.get(int(concept["concept_id"]), {}) if concept else {}
        interpretation_rows.append({
            **neuron_row,
            "matched_neuron_attribute": next(
                (attr for attr in concept.get("intent", [])
                 if attr in {neuron + ">", neuron + "<="}), None
            ) if concept else None,
            "concept_id": concept.get("concept_id") if concept else None,
            "intent_B": ", ".join(concept.get("intent", [])) if concept else None,
            "extent_size_A_fit": concept.get("extent_size") if concept else None,
            "support_fraction_fit": concept.get("support") if concept else None,
            "purity_wrt_nn_prediction_fit": assoc.get(
                "purity_wrt_nn_prediction_fit"
            ) if concept else None,
            "p_benign_given_concept_fit": assoc.get(
                "p_benign_given_concept_fit"
            ) if concept else None,
            "p_malignant_given_concept_fit": assoc.get(
                "p_malignant_given_concept_fit"
            ) if concept else None,
            "purity_wrt_true_diagnosis_fit": concept.get("purity_true_fit") if concept else None,
            "separation": concept.get("separation") if concept else None,
            "n_selected_concepts_containing_neuron": len(matching),
        })
        if concept is not None and data is not None:
            for fit_position in concept.get("extent_indices", []):
                fit_position = int(fit_position)
                extent_rows.append({
                    "neuron": neuron,
                    "concept_id": int(concept["concept_id"]),
                    "fit_position": fit_position,
                    "original_sample_index": int(data.fit_index[fit_position]),
                    "true_diagnosis": "Malignant" if int(data.y_fit[fit_position]) == 1 else "Benign",
                    "nn_prediction": "Malignant" if int(fit_predictions[fit_position]) == 1 else "Benign",
                })
    interpretations = pd.DataFrame(interpretation_rows)
    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        top_neurons.to_csv(output_dir / "top_neurons_tanh_zero.csv", index=False)
        interpretations.to_csv(
            output_dir / "neuron_semantic_interpretations_tanh_zero.csv", index=False
        )
        if data is not None:
            pd.DataFrame(extent_rows).to_csv(
                output_dir / "neuron_concept_extents_tanh_zero.csv", index=False
            )
    return top_neurons, interpretations


def build_test_activation_paths(data, model, background, neuron_context_test,
                                concepts, concept_associations, top_neurons,
                                subgroup_rules=None, max_concepts_per_object=3,
                                output_dir=None):
    """Trace two held-out objects through feature attributes, neurons, concepts.

    Selects the most confident correctly classified object per predicted class
    when available. Contributions are additive contributions to the malignant
    minus benign logit margin, not causal effects.
    """
    from .views import extract_class_view, extract_object_view

    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        x_tensor = torch.as_tensor(data.X_test, dtype=torch.float32, device=device)
        logits = model(x_tensor).cpu().numpy()
        probabilities = torch.softmax(
            torch.as_tensor(logits), dim=1
        ).cpu().numpy()
    predictions = logits.argmax(axis=1)
    truth = np.asarray(data.y_test, dtype=int)
    O_test = extract_object_view(model, data.X_test)
    O_D_test = np.asarray(neuron_context_test, dtype=bool)
    W, bias = extract_class_view(model)
    raw_test = pd.DataFrame(
        data.scaler.inverse_transform(data.X_test), columns=data.feature_names
    )
    feature_columns = list(background["test_context"].columns[:background["n_feature_attributes"]])
    neuron_columns = list(background["test_context"].columns[background["n_feature_attributes"]:])
    association_by_id = {
        int(row["concept_id"]): row
        for _, row in concept_associations.iterrows()
    }
    important_indices = [
        int(str(neuron).split("_")[1]) - 1 for neuron in top_neurons
    ]
    selected_positions = []
    for label in (0, 1):
        predicted_positions = np.flatnonzero(predictions == label)
        correct_positions = predicted_positions[truth[predicted_positions] == label]
        pool = correct_positions if len(correct_positions) else predicted_positions
        if len(pool):
            selected_positions.append(int(pool[np.argmax(probabilities[pool, label])]))

    summary_rows, contribution_rows = [], []
    rules = subgroup_rules if subgroup_rules is not None else pd.DataFrame()
    for position in selected_positions:
        feature_row = background["test_context"].iloc[position]
        active_features = [name for name in feature_columns if bool(feature_row[name])]
        active_neurons = [name for name in neuron_columns if bool(feature_row[name])]
        active_set = set(active_neurons)
        matching = [
            concept for concept in concepts
            if set(concept.get("intent", [])).issubset(active_set)
        ]
        matching.sort(key=lambda concept: (
            association_by_id.get(int(concept["concept_id"]), {}).get(
                "purity_wrt_nn_prediction_fit", 0.0
            ),
            concept.get("support_count", concept.get("extent_size", 0)),
            concept.get("separation", 0.0),
        ), reverse=True)
        chosen_concepts = matching[:max_concepts_per_object]
        active_rules = []
        if len(rules):
            for _, rule in rules.iterrows():
                antecedent = rule.get("antecedent_attributes", [])
                if isinstance(antecedent, str):
                    try:
                        import ast
                        antecedent = ast.literal_eval(antecedent)
                    except (ValueError, SyntaxError):
                        antecedent = [x.strip() for x in antecedent.split(" AND ") if x.strip()]
                if antecedent and all(bool(feature_row.get(attr, False)) for attr in antecedent):
                    active_rules.append(rule.get("rule", ""))
        yhat = int(predictions[position])
        true_label = int(truth[position])
        label_names = {0: "Benign", 1: "Malignant"}
        concept_descriptions = []
        for concept in chosen_concepts:
            assoc = association_by_id.get(int(concept["concept_id"]), {})
            concept_descriptions.append(
                f"C{concept['concept_id']} (fit NN-prediction purity "
                f"{assoc.get('purity_wrt_nn_prediction_fit', float('nan')):.2f}; "
                f"intent: {', '.join(concept.get('intent', []))})"
            )
        sample_index = int(data.test_index[position])
        chosen_concept_ids = ", ".join(
            "C{}".format(concept["concept_id"]) for concept in chosen_concepts
        ) or "no selected fragment concept"
        summary_rows.append({
            "test_position": position,
            "original_sample_index": sample_index,
            "true_diagnosis": label_names[true_label],
            "nn_prediction": label_names[yhat],
            "correct": bool(yhat == true_label),
            "predicted_class_probability": float(probabilities[position, yhat]),
            "benign_logit": float(logits[position, 0]),
            "malignant_logit": float(logits[position, 1]),
            "active_input_feature_attributes": "; ".join(active_features),
            "active_top_neuron_states": "; ".join(
                name for name in active_neurons
                if any(name.startswith(f"neuron_{i+1}") for i in important_indices)
            ),
            "matched_concepts": " | ".join(concept_descriptions),
            "matching_subgroup_rules": " | ".join(active_rules[:5]),
            "natural_language_path": (
                f"Test object {sample_index} has true diagnosis {label_names[true_label]}. "
                f"The Tanh MLP predicts {label_names[yhat]} with probability "
                f"{probabilities[position, yhat]:.3f}. Under fit-derived feature cutoffs, "
                f"it satisfies {', '.join(active_features[:6]) or 'no listed tail feature conditions'}. "
                f"Its binary hidden representation matches {chosen_concept_ids}. "
                f"The matching concepts and rules are post-hoc associations, not causal claims."
            ),
        })
        margin = float(logits[position, 1] - logits[position, 0])
        all_contributions = (W[1] - W[0]) * O_test[position]
        top_contribution_sum = float(all_contributions[important_indices].sum())
        other_contribution_sum = float(all_contributions.sum() - top_contribution_sum)
        bias_difference = float(bias[1] - bias[0])
        for idx in important_indices:
            attr_pos = idx
            attr_neg = idx + O_D_test.shape[1] // 2
            neuron_state = neuron_columns[attr_pos] if O_D_test[position, attr_pos] else neuron_columns[attr_neg]
            contribution = float((W[1, idx] - W[0, idx]) * O_test[position, idx])
            contribution_rows.append({
                "test_position": position,
                "original_sample_index": sample_index,
                "neuron": f"neuron_{idx+1}",
                "activation_value": float(O_test[position, idx]),
                "binary_state": neuron_state,
                "benign_output_weight": float(W[0, idx]),
                "malignant_output_weight": float(W[1, idx]),
                "malignant_minus_benign_contribution": contribution,
                "top_selected_neurons_contribution_sum": top_contribution_sum,
                "other_neurons_contribution_sum": other_contribution_sum,
                "bias_difference_malignant_minus_benign": bias_difference,
                "logit_margin_total": margin,
            })
    summary = pd.DataFrame(summary_rows)
    contributions = pd.DataFrame(contribution_rows)
    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        summary.to_csv(output_dir / "test_activation_paths_tanh_zero.csv", index=False)
        contributions.to_csv(
            output_dir / "test_activation_neuron_contributions_tanh_zero.csv", index=False
        )
    return summary, contributions


def plot_weighted_lattice_fragment(fragment, concept_associations,
                                   output_dir, stem="lattice_fragment_tanh_zero",
                                   focus_concept_ids=None, max_nodes=16):
    """Draw a readable subfragment and label covers with prediction shift.

    Edge weight is the absolute change in the empirical Malignant-prediction
    proportion between adjacent concepts. FCA cover edges themselves are
    unweighted; this is an explicit project-defined overlay.
    """
    import matplotlib.pyplot as plt
    import networkx as nx

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    concepts = fragment.get("concepts", [])
    by_id = {int(c["concept_id"]): c for c in concepts}
    assoc_by_id = {
        int(row["concept_id"]): row
        for _, row in concept_associations.iterrows()
    }
    full_graph = nx.DiGraph()
    for concept_id, concept in by_id.items():
        full_graph.add_node(concept_id, concept=concept)
    for edge in fragment.get("cover_edges", []):
        parent, child = int(edge["parent"]), int(edge["child"])
        if parent in by_id and child in by_id:
            full_graph.add_edge(parent, child)

    # Keep a compact, legible neighborhood around selected neuron concepts.
    selected_nodes = set()
    focus = [int(i) for i in (focus_concept_ids or []) if int(i) in by_id]
    for concept_id in focus:
        selected_nodes.add(concept_id)
        selected_nodes.update(full_graph.predecessors(concept_id))
        selected_nodes.update(full_graph.successors(concept_id))
    if len(selected_nodes) > max_nodes:
        selected_nodes = set(focus[:max_nodes])
    ranked_by_degree = sorted(
        full_graph.nodes,
        key=lambda node: (full_graph.degree(node), by_id[node].get("separation", 0.0)),
        reverse=True,
    )
    for node in ranked_by_degree:
        if len(selected_nodes) >= max_nodes:
            break
        selected_nodes.add(node)
    graph = full_graph.subgraph(selected_nodes).copy()
    # Drop concepts that became isolated after limiting the neighborhood. A
    # fragment should show actual cover relations; isolated concept metadata is
    # retained in the full fragment JSON and interpretation tables.
    if graph.number_of_edges():
        graph = graph.subgraph([node for node in graph if graph.degree(node) > 0]).copy()

    edge_rows = []
    for parent, child in graph.edges:
        p_parent = assoc_by_id.get(parent, {}).get("p_malignant_given_concept_fit", np.nan)
        p_child = assoc_by_id.get(child, {}).get("p_malignant_given_concept_fit", np.nan)
        delta = abs(float(p_child) - float(p_parent)) if pd.notna(p_parent) and pd.notna(p_child) else np.nan
        parent_size = int(by_id[parent].get("extent_size", 0))
        child_size = int(by_id[child].get("extent_size", 0))
        retention = child_size / parent_size if parent_size else np.nan
        graph[parent][child]["weight"] = delta
        edge_rows.append({
            "parent_concept_id": parent,
            "child_concept_id": child,
            "edge_weight_abs_delta_p_malignant_fit": delta,
            "p_malignant_parent_fit": p_parent,
            "p_malignant_child_fit": p_child,
            "extent_retention_child_over_parent": retention,
            "edge_weight_definition": "abs(p_malignant_child_fit - p_malignant_parent_fit)",
        })
    edges_df = pd.DataFrame(edge_rows)
    edges_df.to_csv(output_dir / f"{stem}_weighted_edges.csv", index=False)
    # Topological layers provide a deterministic FCA line-diagram layout.
    try:
        generations = list(nx.topological_generations(graph))
    except nx.NetworkXUnfeasible:
        generations = [set(graph.nodes)]
    layer_by_node = {
        node: layer for layer, generation in enumerate(generations) for node in generation
    }
    node_rows = []
    for node, concept in by_id.items():
        if node not in graph:
            continue
        assoc = assoc_by_id.get(node, {})
        node_rows.append({
            "concept_id": node,
            "intent_B": ", ".join(concept.get("intent", [])),
            "extent_size_A_fit": concept.get("extent_size"),
            "support_fraction_fit": concept.get("support"),
            "dominant_nn_prediction": assoc.get("dominant_nn_prediction"),
            "purity_wrt_nn_prediction_fit": assoc.get("purity_wrt_nn_prediction_fit"),
            "p_malignant_given_concept_fit": assoc.get("p_malignant_given_concept_fit"),
            "lattice_layer": layer_by_node.get(node),
        })
    pd.DataFrame(node_rows).to_csv(
        output_dir / f"{stem}_node_details.csv", index=False
    )

    # The selected covers form a DAG; each disconnected component shares the
    # same rank-based layout convention.
    grouped = {}
    for node in graph.nodes:
        grouped.setdefault(layer_by_node.get(node, 0), []).append(node)
    positions = {}
    for layer, nodes in grouped.items():
        nodes = sorted(nodes)
        for x, node in enumerate(nodes):
            positions[node] = ((x - (len(nodes) - 1) / 2) * 1.8, -layer * 1.8)

    color_map = {"Benign": "#4C78A8", "Malignant": "#E45756"}
    node_colors, node_sizes, labels = [], [], {}
    for node in graph.nodes:
        concept = by_id[node]
        assoc = assoc_by_id.get(node, {})
        dominant = assoc.get("dominant_nn_prediction", "Benign")
        node_colors.append(color_map.get(dominant, "#999999"))
        support = int(concept.get("support_count", concept.get("extent_size", 1)))
        node_sizes.append(2200 + 3.5 * support)
        states = [a.replace("neuron_", "").replace("<=", "−").replace(">", "+") for a in concept["intent"]]
        lines = [" ".join(states[start:start + 2]) for start in range(0, len(states), 2)]
        labels[node] = "\n".join([f"C{node}", *lines])

    width = max(12, min(18, 0.9 * max((len(nodes) for nodes in grouped.values()), default=1)))
    fig, ax = plt.subplots(figsize=(width, 7))
    edge_widths = [
        0.9 + 4.0 * max(0.0, graph[u][v].get("weight", 0.0))
        for u, v in graph.edges
    ]
    nx.draw_networkx_edges(
        graph, positions, ax=ax, arrows=True, arrowsize=12,
        node_size=node_sizes, width=edge_widths, edge_color="#707070", alpha=0.8,
        connectionstyle="arc3,rad=0.04",
    )
    nx.draw_networkx_nodes(
        graph, positions, ax=ax, node_color=node_colors, node_size=node_sizes,
        edgecolors="black", linewidths=0.8,
    )
    nx.draw_networkx_labels(
        graph, positions, labels=labels, ax=ax, font_color="white", font_weight="bold", font_size=8,
    )
    edge_labels = {
        (u, v): f"ΔpM={graph[u][v]['weight']:.5f}"
        for u, v in graph.edges
        if pd.notna(graph[u][v].get("weight"))
    }
    nx.draw_networkx_edge_labels(
        graph, positions, edge_labels=edge_labels, ax=ax, font_size=7,
        label_pos=0.5, rotate=False,
        bbox={"alpha": 0.85, "color": "white", "pad": 1},
    )
    legend_handles = [
        plt.Line2D([0], [0], marker="o", color="w", label=label,
                   markerfacecolor=color, markeredgecolor="black", markersize=10)
        for label, color in color_map.items()
    ]
    ax.legend(handles=legend_handles, title="Dominant MLP prediction", loc="upper right")
    if positions:
        x_values = [xy[0] for xy in positions.values()]
        y_values = [xy[1] for xy in positions.values()]
        ax.set_xlim(min(x_values) - 1.0, max(x_values) + 1.0)
        ax.set_ylim(min(y_values) - 0.9, max(y_values) + 0.9)
    ax.set_title(
        "Weighted fragment of the Tanh–Zero concept lattice\n"
        "Nodes show closed intents (+ above zero, − at or below zero); original covers carry |Δp(Malignant)|",
        fontsize=12,
    )
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(output_dir / f"{stem}.png", dpi=240, bbox_inches="tight")
    fig.savefig(output_dir / f"{stem}.svg", bbox_inches="tight")
    return fig, ax, edges_df
