if __package__:
    from .constraints import ARTIFACTS_DIR, METRICS_PATH, MODEL_PATH, TUNED_PATH
    from .data import X_test, X_train, X_val, y_test, y_train, y_val
    from .models import make_model, rmse
    from .training import train_xgboost
    from .tuning import tune
else:
    from constraints import ARTIFACTS_DIR, METRICS_PATH, MODEL_PATH, TUNED_PATH
    from data import X_test, X_train, X_val, y_test, y_train, y_val
    from models import make_model
    from models import rmse
    from training import train_xgboost
    from tuning import tune

import json
import pandas as pd
from sklearn.metrics import r2_score


def main():
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    best_params = tune(
        X_train,
        y_train,
        X_val,
        y_val,
        make_model(n_estimators=5000, early_stopping_rounds=50),
        save_path=TUNED_PATH,
    )

    X_final_train = pd.concat([X_train, X_val])
    y_final_train = pd.concat([y_train, y_val])
    model = train_xgboost(X_final_train, y_final_train, best_params)

    predictions = model.predict(X_test)
    metrics = {
        "rmse": float(rmse(y_test, predictions)),
        "r2": float(r2_score(y_test, predictions)),
    }
    model.save_model(str(MODEL_PATH))
    with METRICS_PATH.open("w", encoding="utf-8") as metrics_file:
        json.dump(metrics, metrics_file, indent=4)

    print(f"Test RMSE: {metrics['rmse']:.4f}")
    print(f"Test R2: {metrics['r2']:.4f}")
    print(f"Saved model: {MODEL_PATH}")
    print(f"Saved metrics: {METRICS_PATH}")
    
if __name__ == "__main__":
    main()