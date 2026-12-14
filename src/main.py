if __package__:
    from .constraints import ARTIFACTS_DIR, METRICS_PATH, MODEL_PATH, PLOTS_DIR, SEED, TUNED_PATH
    from .data import X_test, X_train, X_val, y_test, y_train, y_val
    from .models import make_model, rmse
    from .plots import make_plots
    from .training import train_xgboost
    from .tuning import tune
else:
    from constraints import ARTIFACTS_DIR, METRICS_PATH, MODEL_PATH, PLOTS_DIR, SEED, TUNED_PATH
    from data import X_test, X_train, X_val, y_test, y_train, y_val
    from models import make_model
    from models import rmse
    from plots import make_plots
    from training import train_xgboost
    from tuning import tune

import json
import click
import optuna
import pandas as pd
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error


def main(plots_only=False):
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    X_final_train = pd.concat([X_train, X_val])
    y_final_train = pd.concat([y_train, y_val])

    if plots_only:
        model = make_model()
        model.load_model(str(MODEL_PATH))
        study = None
    else:
        study = optuna.create_study(
            direction="minimize",
            sampler=optuna.samplers.TPESampler(seed=SEED),
        )
        best_params = tune(
            X_train,
            y_train,
            X_val,
            y_val,
            make_model(n_estimators=5000, early_stopping_rounds=50),
            save_path=TUNED_PATH,
            study=study,
        )
        model = train_xgboost(X_final_train, y_final_train, best_params)

        predictions = model.predict(X_test)
        metrics = {
            "rmse": float(rmse(y_test, predictions)),
            "r2": float(r2_score(y_test, predictions)),
        }
        model.save_model(str(MODEL_PATH))
        with METRICS_PATH.open("w", encoding="utf-8") as metrics_file:
            json.dump(metrics, metrics_file, indent=4)

    make_plots(
        model=model,
        X_train=X_final_train,
        y_train=y_final_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        study=study,
        outdir=PLOTS_DIR,
    )

    if not plots_only:
        print(f"Test RMSE: {metrics['rmse']:.4f}")
        print(f"Test R2: {metrics['r2']:.4f}")
        print(f"Saved model: {MODEL_PATH}")
        print(f"Saved metrics: {METRICS_PATH}")
    

@click.command()
@click.option("--plots-only", is_flag=True, help="Generate plots from the saved model without retraining.")
def cli(plots_only):
    main(plots_only=plots_only)


if __name__ == "__main__":
    cli()