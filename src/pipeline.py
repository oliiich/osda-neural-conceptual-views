import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .config import (
    ACTIVATIONS,
    DATA_PATH,
    OUTPUT_DIR,
    RANDOM_SEED,
    THRESHOLD_CONFIGS,
    THRESHOLD_METHODS,
)
from .data import eda_summary, make_splits, save_split_metadata
from .fca_analysis import mine_duquenne_guigues_basis, save_rows
from .local_explanations import explain_two_test_examples
from .metrics import class_separation, classification_metrics, fidelity_metrics
from .scaling import scale_class_view, scale_object_view
from .subgroup import discover_subgroups, discover_with_pysubgroup
from .surrogates import evaluate_surrogates
from .train import train_all
from .views import (
    extract_class_view,
    extract_object_view,
    nearest_class_view_prediction,
    verify_logit_reconstruction,
)


def _predict(model, X):
    device = next(model.parameters()).device
    with torch.no_grad():
        logits = model(torch.as_tensor(X, dtype=torch.float32, device=device))
    return logits.argmax(dim=1).cpu().numpy()


def run_surrogate_analysis(data, models, seed=RANDOM_SEED,
                           threshold_methods=THRESHOLD_METHODS,
                           output_dir=OUTPUT_DIR):
    """Evaluate many-valued and symbolic surrogates, independently of FCA mining."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    model_metrics, mv_rows, fidelity_rows, class_rows = [], [], [], []

    for activation, model in models.items():
        model.eval()
        recon = verify_logit_reconstruction(model, data.X_test)
        pred_fit = _predict(model, data.X_fit)
        pred_test = _predict(model, data.X_test)
        model_metrics.append({
            "activation": activation,
            **classification_metrics(data.y_test, pred_test),
            **{f"reconstruction_{k}": str(v) for k, v in recon.items()},
        })

        O_fit = extract_object_view(model, data.X_fit)
        O_test = extract_object_view(model, data.X_test)
        W, _ = extract_class_view(model)
        np.savez_compressed(out / f"views_{activation}.npz",
                            O_fit=O_fit, O_test=O_test, W=W)

        # Many-valued class-prototype 1-NN on continuous O and W.
        for metric_name in ("euclidean", "cosine"):
            mv_pred = nearest_class_view_prediction(O_test, W, metric_name)
            mv_rows.append({
                "activation": activation, "metric": metric_name,
                **fidelity_metrics(pred_test, mv_pred, data.y_test),
            })

        # Symbolic threshold study: four standard surrogates plus class-prototype 1-NN.
        for experiment in threshold_methods:
            object_method, class_method = THRESHOLD_CONFIGS[experiment]
            neuron_names = [f"neuron_{i+1}" for i in range(O_fit.shape[1])]
            OD_fit, o_meta = scale_object_view(O_fit, O_fit, object_method, neuron_names)
            OD_test, _ = scale_object_view(O_fit, O_test, object_method, neuron_names)
            WD, w_meta = scale_class_view(W, class_method, neuron_names)

            standard_rows, _ = evaluate_surrogates(
                OD_fit, pred_fit, OD_test, pred_test,
                y_eval=data.y_test, seed=seed,
            )
            prototype_pred = np.count_nonzero(
                OD_test[:, None, :] != WD[None, :, :], axis=2
            ).argmin(axis=1)
            row_meta = {
                "activation": activation,
                "threshold": experiment,
                "object_threshold_method": object_method,
                "class_threshold_method": class_method,
                "object_threshold": o_meta["threshold"],
                "class_threshold": w_meta["threshold"],
            }
            fidelity_rows.append({
                **row_meta, "surrogate": "SymbolicClassPrototype1NN",
                **fidelity_metrics(pred_test, prototype_pred, data.y_test),
            })
            for row in standard_rows:
                fidelity_rows.append({**row_meta, **row})

            np.savez_compressed(
                out / f"symbolic_{activation}_{experiment}.npz",
                O_D_fit=OD_fit, O_D_test=OD_test, W_D=WD,
            )
            separation = class_separation(WD)
            class_rows.append({
                "activation": activation, "threshold": experiment,
                "class_threshold_method": class_method,
                "class_separation": separation,
                "class_rows_unique": bool(separation == 1.0),
            })

    model_df = pd.DataFrame(model_metrics)
    mv_df = pd.DataFrame(mv_rows)
    fidelity_df = pd.DataFrame(fidelity_rows)
    class_df = pd.DataFrame(class_rows)
    model_df.to_csv(out / "model_metrics.csv", index=False)
    mv_df.to_csv(out / "many_valued_fidelity.csv", index=False)
    fidelity_df.to_csv(out / "surrogate_fidelity.csv", index=False)
    class_df.to_csv(out / "class_separation.csv", index=False)
    return {
        "model_metrics": model_df,
        "many_valued_fidelity": mv_df,
        "fidelity": fidelity_df,
        "class_separation": class_df,
    }


def run_fca_analysis(
    data,
    models,
    output_dir=OUTPUT_DIR,
    min_support_fraction=0.05,
    max_intent_size=4,
    purity_threshold=0.8,
    top_n=30,
):
    """Compare zero-threshold models and the paired Tanh median configuration."""
    from .concept_selection import evaluate_fragment, select_fragment

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    summaries = []
    for activation, model in models.items():
        fit = extract_object_view(model, data.X_fit)
        test = extract_object_view(model, data.X_test)
        pred_fit, pred_test = _predict(model, data.X_fit), _predict(model, data.X_test)
        names = [f"neuron_{i + 1}" for i in range(fit.shape[1])]
        experiments = (
            ["zero", "neuron_wise_O_median"] if activation == "tanh" else ["zero"]
        )
        for experiment in experiments:
            obj_method, cls_method = THRESHOLD_CONFIGS[experiment]
            matrix, meta = scale_object_view(fit, fit, obj_method, names)
            evaluation, _ = scale_object_view(fit, test, obj_method, names)
            weights, _ = extract_class_view(model)
            prototypes, _ = scale_class_view(weights, cls_method, names)
            predicted = (evaluation[:, None] != prototypes).sum(axis=2).argmin(axis=1)
            fragment, counts, pure = select_fragment(
                matrix,
                meta["attributes"],
                pred_fit,
                data.y_fit,
                min_support_fraction,
                max_intent_size,
                purity_threshold,
                top_n,
            )
            selected = fragment["concepts"]
            quality, coverage = evaluate_fragment(evaluation, pred_test, selected)
            _, fit_coverage = evaluate_fragment(matrix, pred_fit, selected)
            pure_rows, pure_coverage = evaluate_fragment(evaluation, pred_test, pure)
            stem = f"{activation}_{experiment}"
            fragment["selection"] = {
                "min_support_fraction": min_support_fraction,
                "max_final_intent_size": max_intent_size,
                "fit_purity_threshold": purity_threshold,
                "purity_target": "MLP prediction",
                "top_n": top_n,
            }
            (out / f"fcapy_lattice_fragment_{stem}.json").write_text(
                json.dumps(fragment, indent=2)
            )
            save_rows(selected, out / f"concepts_top_{top_n}_{stem}.csv")
            save_rows(quality, out / f"concept_quality_{stem}.csv")
            dg = mine_duquenne_guigues_basis(matrix, meta["attributes"])
            if dg["n_closed"] != counts["full_lattice_size"]:
                raise RuntimeError("Lectic closed-set count disagrees with FCApy CbO.")
            save_rows(dg["implications"], out / f"implications_dg_{stem}.csv")
            variable = matrix.any(axis=0) & ~matrix.all(axis=0)

            def average(values):
                values = list(values)
                return float(np.mean(values)) if values else np.nan

            summaries.append(
                dict(
                    activation=activation,
                    threshold=experiment,
                    **counts,
                    lattice_algorithm=fragment["algorithm"],
                    **fragment["selection"],
                    mean_intent_size=average(c["intent_size"] for c in selected),
                    mean_effective_intent_size=average(
                        variable[c["intent_indices"]].sum() for c in selected
                    ),
                    mean_purity_nn_fit=average(c["purity_nn_fit"] for c in selected),
                    fit_coverage=fit_coverage,
                    test_coverage_selected_concepts=coverage,
                    mean_fixed_class_agreement=average(
                        r["fixed_class_agreement"]
                        for r in quality
                        if r["extent_size_eval"]
                    ),
                    n_pure_selected=len(pure),
                    pure_test_coverage=pure_coverage,
                    pure_mean_fixed_class_agreement=average(
                        r["fixed_class_agreement"]
                        for r in pure_rows
                        if r["extent_size_eval"]
                    ),
                    class_separation=class_separation(prototypes),
                    **fidelity_metrics(pred_test, predicted, data.y_test),
                    n_dg_implications=len(dg["implications"]),
                )
            )
    summary = pd.DataFrame(summaries)
    summary.to_csv(out / "fca_summary.csv", index=False)
    return {"fca_summary": summary}


def run_explanation_analysis(data, models, seed=RANDOM_SEED, output_dir=OUTPUT_DIR):
    """Run original-feature subgroup discovery and local LIME explanations."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    raw_fit = data.scaler.inverse_transform(data.X_fit)
    for activation, model in models.items():
        pred_fit = _predict(model, data.X_fit)
        save_rows(
            explain_two_test_examples(model, data, data.feature_names,
                                      activation, seed=seed),
            out / f"lime_{activation}.csv",
        )
        save_rows(
            discover_subgroups(raw_fit, pred_fit, data.feature_names),
            out / f"subgroups_{activation}.csv",
        )
        save_rows(
            discover_with_pysubgroup(raw_fit, pred_fit, data.feature_names),
            out / f"pysubgroup_{activation}.csv",
        )


def run(data_path=DATA_PATH, seed=RANDOM_SEED, threshold_methods=THRESHOLD_METHODS,
        data=None, models=None, histories=None):
    """Run the complete project pipeline by orchestrating separate analysis stages."""
    out = Path(OUTPUT_DIR)
    out.mkdir(parents=True, exist_ok=True)
    (out / "eda").mkdir(exist_ok=True)
    data = data or make_splits(data_path, seed=seed)
    save_split_metadata(data, out / "split_metadata.json")
    summary = eda_summary(data_path)
    summary["feature_summary"].to_csv(out / "eda" / "feature_summary.csv")
    summary["correlation"].to_csv(out / "eda" / "feature_correlations.csv")
    (out / "eda" / "dataset_summary.json").write_text(
        json.dumps({k: v for k, v in summary.items()
                    if k not in ("feature_summary", "correlation")}, indent=2),
        encoding="utf-8",
    )
    if models is None:
        models, histories = train_all(data, ACTIVATIONS, seed=seed)

    surrogate = run_surrogate_analysis(
        data, models, seed=seed, threshold_methods=threshold_methods, output_dir=out
    )
    fca = run_fca_analysis(data, models, output_dir=out)
    run_explanation_analysis(data, models, seed=seed, output_dir=out)
    (out / "training_history.json").write_text(
        json.dumps(histories, indent=2), encoding="utf-8"
    )
    return {
        "models": models, "histories": histories,
        **surrogate, **fca,
    }


if __name__ == "__main__":
    results = run()
    print(results["model_metrics"].to_string(index=False))
    print(results["fidelity"].to_string(index=False))

