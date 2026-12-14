"""Step 3: measure how good the model is (with confidence intervals) and draw plots."""
import matplotlib

matplotlib.use("Agg")                      # draw to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from preprocessing import ROOT

FIG_DIR = ROOT / "reports" / "figures"
RESULTS_PATH = ROOT / "reports" / "model_results.csv"


def metrics(y_true, y_pred):
    """RMSE and MAE are average errors in dollars; R2 is the share of variation explained."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    err = y_true - y_pred
    return {
        "RMSE": np.sqrt(np.mean(err ** 2)),
        "MAE": np.mean(np.abs(err)),
        "R2": 1 - np.sum(err ** 2) / np.sum((y_true - y_true.mean()) ** 2),
    }


def bootstrap_ci(y_true, y_pred, n_boot=1000, seed=42):
    """95% confidence interval for each metric.

    Idea: re-draw the test set with replacement 1,000 times, recompute the
    metrics each time, and keep the middle 95% of the results.
    """
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    rng = np.random.default_rng(seed)
    results = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y_true), len(y_true))
        results.append(metrics(y_true[i], y_pred[i]))
    results = pd.DataFrame(results)
    return {m: (results[m].quantile(0.025), results[m].quantile(0.975)) for m in results}


def evaluate_model(model, X_train, y_train, X_test, y_test):
    """Build the results table, save it, and return it."""
    train_m = metrics(y_train, model.predict(X_train))
    test_pred = model.predict(X_test)
    test_m = metrics(y_test, test_pred)
    ci = bootstrap_ci(y_test, test_pred)
    table = pd.DataFrame({
        "metric": list(test_m),
        "train": [train_m[m] for m in test_m],
        "test": [test_m[m] for m in test_m],
        "test_ci_low": [ci[m][0] for m in test_m],
        "test_ci_high": [ci[m][1] for m in test_m],
    }).round(4)
    RESULTS_PATH.parent.mkdir(exist_ok=True)
    table.to_csv(RESULTS_PATH, index=False)
    return table


def save_plots(model, X_test, y_test, study=None):
    """Save 4 easy-to-read charts into reports/figures/."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    pred = model.predict(X_test)

    # 1. Predicted vs actual: dots close to the red line = good predictions
    plt.figure(figsize=(6, 6))
    plt.scatter(y_test, pred, s=6, alpha=0.3)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--")
    plt.xlabel("Actual price"); plt.ylabel("Predicted price"); plt.title("Predicted vs actual")
    plt.tight_layout(); plt.savefig(FIG_DIR / "actual_vs_predicted.png", dpi=120); plt.close()

    # 2. Errors: should be centred on 0
    plt.figure(figsize=(7, 4))
    plt.hist(y_test - pred, bins=60)
    plt.axvline(0, color="r", ls="--")
    plt.xlabel("Actual - predicted"); plt.title("Prediction errors")
    plt.tight_layout(); plt.savefig(FIG_DIR / "errors.png", dpi=120); plt.close()

    # 3. Which columns matter most to the model
    names = model.named_steps["preprocess"].get_feature_names_out()
    importance = pd.Series(model.named_steps["forest"].feature_importances_, index=names)
    importance.sort_values().plot.barh(figsize=(7, 5), title="Feature importance")
    plt.tight_layout(); plt.savefig(FIG_DIR / "feature_importance.png", dpi=120); plt.close()

    # 4. How Optuna's search improved over the trials
    if study is not None:
        scores = [t.value for t in study.trials]
        plt.figure(figsize=(7, 4))
        plt.plot(scores, "o", alpha=0.5, label="each trial")
        plt.plot(pd.Series(scores).cummin(), "r-", label="best so far")
        plt.xlabel("Trial"); plt.ylabel("CV RMSE"); plt.title("Optuna search"); plt.legend()
        plt.tight_layout(); plt.savefig(FIG_DIR / "optuna_history.png", dpi=120); plt.close()
