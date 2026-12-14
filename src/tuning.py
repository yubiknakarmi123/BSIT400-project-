import optuna
import json
from functools import partial
from pathlib import Path

from sklearn.base import clone

if __package__:
    from .constraints import SEED
    from .models import rmse
else:
    from constraints import SEED
    from models import rmse


def objective(trial, X_train, y_train, X_val, y_val, model):
    params = {
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "min_child_weight": trial.suggest_float("min_child_weight", 1, 20, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "gamma": trial.suggest_float("gamma", 1e-8, 1.0, log=True),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
    }
    trial_model = clone(model).set_params(**params)
    trial_model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    trial.set_user_attr("n_estimators", trial_model.best_iteration + 1)
    return rmse(y_val, trial_model.predict(X_val))


def tune(X_train, y_train, X_val, y_val, model, save_path, n_trials=50, study=None):
    if study is None:
        study = optuna.create_study(
            direction="minimize",
            sampler=optuna.samplers.TPESampler(seed=SEED),
        )
    
    study.optimize(partial(objective, X_train=X_train, y_train=y_train, 
                           X_val=X_val, y_val=y_val, model=model), 
                   n_trials=n_trials, show_progress_bar=True)
    
    best_params = dict(study.best_params)
    best_params["n_estimators"] = study.best_trial.user_attrs["n_estimators"]

    output_path = Path(save_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(best_params, f, indent=4)

    return best_params