
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def _finish(fig, outdir, name):
    fig.tight_layout()
    fig.savefig(Path(outdir) / name, dpi=150)
    plt.close(fig)


def make_plots(model, X_train, y_train, X_val, y_val, X_test, y_test, study=None, outdir="plots"):
    Path(outdir).mkdir(parents=True, exist_ok=True)
    y = np.asarray(y_test)
    pred = model.predict(X_test)
    resid = y - pred

    metrics = {
        "rmse": float(np.sqrt(mean_squared_error(y, pred))),
        "mae": float(mean_absolute_error(y, pred)),
        "r2": float(r2_score(y, pred)),
    }

    # predicted vs actual
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y, pred, s=4, alpha=0.3)
    lims = [min(y.min(), pred.min()), max(y.max(), pred.max())]
    ax.plot(lims, lims, "r--", label="Perfect prediction")
    ax.set(xlabel="Actual ($100,000s)", ylabel="Predicted ($100,000s)", title="Predicted vs actual (test set)")
    ax.legend()
    _finish(fig, outdir, "1_predicted_vs_actual.png")

    # residual and predictoin
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(pred, resid, s=4, alpha=0.3)
    ax.axhline(0, color="r", linestyle="--")
    ax.set(xlabel="Predicted ($100,000s)", ylabel="Residual (actual - predicted)", title="Residuals vs predicted")
    _finish(fig, outdir, "2_residuals_vs_predicted.png")

    # histogram
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(resid, bins=60)
    ax.axvline(0, color="r", linestyle="--")
    ax.set(xlabel="Residual ($100,000s)", ylabel="Count", title="Residual distribution")
    _finish(fig, outdir, "3_residual_histogram.png")

    # feature importance
    imp = pd.Series(model.feature_importances_, index=X_train.columns).sort_values()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(imp.index, imp.values)
    ax.set(xlabel="Importance", title="XGBoost feature importance")
    _finish(fig, outdir, "4_feature_importance.png")

    #  Error by true price range (the last bin holds the capped rows)
    edges = [0, 1, 2, 3, 4, 5, np.inf]
    labels = ["<1", "1-2", "2-3", "3-4", "4-5", "at cap"]
    bins = pd.cut(pd.Series(y), edges, labels=labels, right=False)
    err = pd.DataFrame({"bin": bins, "sq": resid ** 2})
    grouped = err.groupby("bin", observed=True)["sq"].agg(["mean", "count"])
    rmse_by_bin = np.sqrt(grouped["mean"])
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(rmse_by_bin.index.astype(str), rmse_by_bin.values)
    for bar, n in zip(bars, grouped["count"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"n={n}", ha="center", va="bottom", fontsize=8)
    ax.set(xlabel="Actual house value ($100,000s)", ylabel="RMSE", title="Test RMSE by price range")
    _finish(fig, outdir, "5_error_by_price_range.png")

    # 6 error map
    abs_err = np.abs(resid)
    fig, ax = plt.subplots(figsize=(7, 6))
    sc = ax.scatter(X_test["Longitude"], X_test["Latitude"], c=abs_err, s=5,
                    cmap="viridis", vmax=np.percentile(abs_err, 95))
    fig.colorbar(sc, ax=ax, label="Absolute error ($100,000s, clipped at 95th percentile)")
    ax.set(xlabel="Longitude", ylabel="Latitude", title="Where the model is wrong (test set)")
    _finish(fig, outdir, "6_error_map.png")

    # 7 Learning curve: refit a copy of the model while recording train and validation RMSE
    m = clone(model)
    m.fit(X_train, y_train, eval_set=[(X_train, y_train), (X_val, y_val)], verbose=False)
    hist = m.evals_result()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(hist["validation_0"]["rmse"], label="Train")
    ax.plot(hist["validation_1"]["rmse"], label="Validation")
    ax.set(xlabel="Number of trees", ylabel="RMSE", title="Learning curve")
    ax.legend()
    _finish(fig, outdir, "7_learning_curve.png")

    # 8 Optuna plots (matplotlib backend, no plotly needed)
    if study is not None:
        from optuna.visualization.matplotlib import plot_optimization_history, plot_param_importances
        ax = plot_optimization_history(study)
        _finish(ax.figure, outdir, "8_optuna_history.png")
        ax = plot_param_importances(study)
        _finish(ax.figure, outdir, "9_optuna_param_importance.png")

    print("Saved plots to", Path(outdir).resolve())
    return metrics