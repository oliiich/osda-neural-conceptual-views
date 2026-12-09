from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from .metrics import fidelity_metrics


def make_surrogates(seed=42):
    """1-NN plus four standard symbolic-view baselines."""
    return {
        "1NN": KNeighborsClassifier(n_neighbors=1, metric="hamming"),
        "LogisticRegression": LogisticRegression(max_iter=2000, random_state=seed),
        "SVM_RBF": SVC(kernel="rbf", C=1.0, gamma="scale", random_state=seed),
        "DecisionTree": DecisionTreeClassifier(max_depth=4, min_samples_leaf=5,
                                                random_state=seed),
        "RandomForest": RandomForestClassifier(n_estimators=300, max_depth=6,
                                                min_samples_leaf=3, random_state=seed,
                                                n_jobs=-1),
    }


def evaluate_surrogates(X_fit_binary, blackbox_fit_pred, X_eval_binary,
                        blackbox_eval_pred, y_eval=None, seed=42):
    """Fit surrogates to black-box labels; evaluate agreement on held-out data."""
    rows = []
    fitted = {}
    for name, estimator in make_surrogates(seed).items():
        estimator.fit(X_fit_binary, blackbox_fit_pred)
        pred = estimator.predict(X_eval_binary)
        row = {"surrogate": name, **fidelity_metrics(blackbox_eval_pred, pred, y_eval)}
        rows.append(row)
        fitted[name] = estimator
    return rows, fitted

