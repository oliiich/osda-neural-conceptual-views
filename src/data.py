from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from .config import DATA_PATH, RANDOM_SEED, TEST_SIZE, VALIDATION_SIZE


@dataclass
class DataBundle:
    feature_names: list
    X_fit: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    y_fit: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    fit_index: np.ndarray
    val_index: np.ndarray
    test_index: np.ndarray
    scaler: StandardScaler
    diagnosis_names: tuple = ("Benign", "Malignant")


def load_raw_data(path=DATA_PATH):
    """Read WDBC CSV; exclude ID and encode B=0, M=1."""
    frame = pd.read_csv(Path(path))
    # The supplied CSV has a trailing delimiter, creating an empty Unnamed column.
    frame = frame.loc[:, ~frame.columns.astype(str).str.match(r"^Unnamed:")]
    required = {"id", "diagnosis"}
    missing = required.difference(frame.columns.str.lower())
    if missing:
        raise ValueError(f"CSV is missing required columns: {sorted(missing)}")
    # Normalize header lookup while preserving actual numeric feature names.
    cols = {str(c).lower(): c for c in frame.columns}
    id_col, target_col = cols["id"], cols["diagnosis"]
    feature_cols = [c for c in frame.columns if c not in (id_col, target_col)]
    X = frame[feature_cols].apply(pd.to_numeric, errors="raise")
    y_text = frame[target_col].astype(str).str.strip().str.upper()
    unknown = sorted(set(y_text) - {"B", "M"})
    if unknown:
        raise ValueError(f"Unexpected diagnosis labels: {unknown}")
    y = y_text.map({"B": 0, "M": 1}).to_numpy(dtype=np.int64)
    if X.shape[1] != 30:
        raise ValueError(f"Expected 30 predictors after excluding ID/diagnosis, got {X.shape[1]}")
    if X.isna().any().any():
        raise ValueError("Input CSV contains missing feature values.")
    return X, y, frame


def make_splits(path=DATA_PATH, seed=RANDOM_SEED, test_size=TEST_SIZE,
                validation_size=VALIDATION_SIZE):
    """Stratify outer test split and inner validation split; fit scaler on fit only."""
    X_df, y, _ = load_raw_data(path)
    indices = np.arange(len(y))
    fitval_idx, test_idx = train_test_split(
        indices, test_size=test_size, random_state=seed, stratify=y
    )
    fit_idx, val_idx = train_test_split(
        fitval_idx, test_size=validation_size, random_state=seed, stratify=y[fitval_idx]
    )
    scaler = StandardScaler()
    X_fit = scaler.fit_transform(X_df.iloc[fit_idx])
    X_val = scaler.transform(X_df.iloc[val_idx])
    X_test = scaler.transform(X_df.iloc[test_idx])
    return DataBundle(
        feature_names=list(X_df.columns),
        X_fit=X_fit.astype(np.float32),
        X_val=X_val.astype(np.float32),
        X_test=X_test.astype(np.float32),
        y_fit=y[fit_idx], y_val=y[val_idx], y_test=y[test_idx],
        fit_index=fit_idx, val_index=val_idx, test_index=test_idx, scaler=scaler,
    )


def eda_summary(path=DATA_PATH):
    X, y, frame = load_raw_data(path)
    return {
        "rows": len(frame),
        "features": X.shape[1],
        "class_counts": pd.Series(y).map({0: "Benign", 1: "Malignant"}).value_counts().to_dict(),
        "missing_values": int(X.isna().sum().sum()),
        "duplicate_rows": int(frame.duplicated().sum()),
        "feature_summary": X.describe().T,
        "correlation": X.corr(),
    }


def save_split_metadata(bundle, output_path):
    import json
    from pathlib import Path
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "fit_indices": bundle.fit_index.tolist(),
        "validation_indices": bundle.val_index.tolist(),
        "test_indices": bundle.test_index.tolist(),
        "feature_names": bundle.feature_names,
        "scaler_mean": bundle.scaler.mean_.tolist(),
        "scaler_scale": bundle.scaler.scale_.tolist(),
        "label_encoding": {"B": 0, "M": 1},
    }
    Path(output_path).write_text(json.dumps(payload, indent=2), encoding="utf-8")




