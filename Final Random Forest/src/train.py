"""Step 2: tune the Random Forest with Optuna, then train and save it."""
import json

import joblib
import optuna
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import Pipeline

from preprocessing import ROOT, build_preprocessor

MODEL_PATH = ROOT / "models" / "regression_model.pkl"
PARAMS_PATH = ROOT / "models" / "best_params.json"


def make_model(X_train, **rf_params):
    """A pipeline = preprocessing step + Random Forest, chained together."""
    return Pipeline([
        ("preprocess", build_preprocessor(X_train)),
        ("forest", RandomForestRegressor(random_state=42, n_jobs=-1, **rf_params)),
    ])


def tune(X_train, y_train, n_trials=30):
    """Let Optuna try `n_trials` different settings and keep the best one.

    Every trial: pick settings -> score them with 3-fold cross-validation on the
    TRAINING data -> report the error (RMSE). Optuna learns from earlier trials
    to choose better settings next time.
    """
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        settings = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 300, step=50),   # number of trees
            "max_depth": trial.suggest_int("max_depth", 8, 30),                     # how deep each tree grows
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),     # rows needed to split a node
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),       # rows needed in a leaf
            "max_features": trial.suggest_float("max_features", 0.3, 1.0),          # share of columns tried per split
            "max_samples": trial.suggest_float("max_samples", 0.5, 1.0),            # share of rows each tree sees (bootstrap)
        }
        model = make_model(X_train, **settings)
        cv = KFold(n_splits=3, shuffle=True, random_state=42)
        score = cross_val_score(model, X_train, y_train, cv=cv,
                                scoring="neg_root_mean_squared_error")
        return -score.mean()          # Optuna minimises, so lower RMSE = better

    study = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials)
    return study


def train_model(X_train, y_train, params):
    """Fit the final model on all training data using the chosen settings."""
    return make_model(X_train, **params).fit(X_train, y_train)


def save_model(model, params):
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH, compress=3)
    PARAMS_PATH.write_text(json.dumps(params, indent=2))


def load_model():
    return joblib.load(MODEL_PATH)
