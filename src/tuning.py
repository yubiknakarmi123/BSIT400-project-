import json
from functools import partial
from pathlib import Path

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from sklearn.pipeline import Pipeline

import optuna

if __package__:
    from .constraints import SEED
else:
    from constraints import SEED


XGBOOST_SEARCH_SPACE = {
    "learning_rate": {"type": "float", "low": 0.01, "high": 0.2, "log": True},
    "max_depth": {"type": "int", "low": 3, "high": 10},
    "min_child_weight": {"type": "float", "low": 1, "high": 20, "log": True},
    "subsample": {"type": "float", "low": 0.6, "high": 1.0},
    "colsample_bytree": {"type": "float", "low": 0.6, "high": 1.0},
    "gamma": {"type": "float", "low": 1e-8, "high": 1.0, "log": True},
    "reg_alpha": {"type": "float", "low": 1e-8, "high": 10.0, "log": True},
    "reg_lambda": {"type": "float", "low": 1e-3, "high": 10.0, "log": True},
}

RANDOM_FOREST_SEARCH_SPACE = {
    "n_estimators": {"type": "int", "low": 100, "high": 500, "step": 50},
    "max_depth": {"type": "categorical", "choices": [None, 10, 20, 30]},
    "min_samples_split": {"type": "int", "low": 2, "high": 10},
    "min_samples_leaf": {"type": "int", "low": 1, "high": 5},
    "max_features": {"type": "categorical", "choices": [0.33, 0.5, 0.75, 1.0]},
}


def _model_info(model):
    """Return the supported estimator type and final pipeline-step prefix."""
    if isinstance(model, Pipeline):
        step_name, estimator = model.steps[-1]
        prefix = f"{step_name}__"
    else:
        estimator = model
        prefix = ""

    if isinstance(estimator, RandomForestRegressor):
        return "random_forest", prefix
    if hasattr(estimator, "get_booster"):
        if prefix:
            raise TypeError("XGBoost tuning expects an estimator, not a Pipeline.")
        return "xgboost", prefix
    raise TypeError(
        "tune supports RandomForestRegressor and XGBoost estimators."
    )


def _suggest_parameter(trial, name, spec):
    kind = spec["type"]
    if kind == "int":
        return trial.suggest_int(
            name,
            spec["low"],
            spec["high"],
            step=spec.get("step", 1),
            log=spec.get("log", False),
        )
    if kind == "float":
        return trial.suggest_float(
            name,
            spec["low"],
            spec["high"],
            log=spec.get("log", False),
        )
    if kind == "categorical":
        return trial.suggest_categorical(name, spec["choices"])
    raise ValueError(f"Unsupported search-space type {kind!r} for {name!r}.")


def objective(trial, X_train, y_train, X_val, y_val, model, search_space=None):
    """Evaluate one Optuna trial for an XGBoost or Random Forest regressor."""
    model_kind, prefix = _model_info(model)

    if search_space is None:
        search_space = (
            XGBOOST_SEARCH_SPACE
            if model_kind == "xgboost"
            else RANDOM_FOREST_SEARCH_SPACE
        )

    params = {}
    for name, spec in search_space.items():
        parameter_name = f"{prefix}{name}"
        params[parameter_name] = _suggest_parameter(
            trial, parameter_name, spec
        )

    trial_model = clone(model).set_params(**params)

    if model_kind == "xgboost":
        trial_model.fit(
            X_train, y_train, eval_set=[(X_val, y_val)], verbose=False
        )
        best_iteration = getattr(trial_model, "best_iteration", None)

        n_estimators = (
            best_iteration + 1
            if best_iteration is not None
            else trial_model.get_params()["n_estimators"]
        )
        trial.set_user_attr("n_estimators", int(n_estimators))
    else:
        trial_model.fit(X_train, y_train)

    predictions = trial_model.predict(X_val)
    return float(np.sqrt(mean_squared_error(y_val, predictions)))


def tune(
    X_train,
    y_train,
    X_val,
    y_val,
    model,
    save_path,
    n_trials=50,
    study=None,
    search_space=None,
):
    """Tune a supported regressor and save its best parameters as JSON.

    `search_space` maps estimator parameter names to editable Optuna specs.
    Supported spec types are `int`, `float`, and `categorical`.
    The output filename is selected from the estimator type.
    """
    model_kind, prefix = _model_info(model)
    if study is None:
        study = optuna.create_study(
            direction="minimize",
            sampler=optuna.samplers.TPESampler(seed=SEED),
        )

    study.optimize(
        partial(
            objective,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            model=model,
            search_space=search_space,
        ),
        n_trials=n_trials,
        show_progress_bar=True,
    )

    best_params = dict(study.best_params)

    if model_kind == "xgboost":
        best_params[f"{prefix}n_estimators"] = (
            study.best_trial.user_attrs["n_estimators"]
        )

    output_path = Path(save_path).with_name(f"{model_kind}_tuned_params.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(best_params, f, indent=4)

    return best_params
