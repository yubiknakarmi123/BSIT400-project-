"""Run everything with one command:  python main.py

clean -> split -> tune with Optuna -> train -> evaluate -> save model and reports

Options:
    --trials 50     number of Optuna trials (default 20)
    --skip-tune     reuse models/best_params.json instead of tuning again
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from evaluate import evaluate_model, save_plots          # noqa: E402
from preprocessing import (CLEAN_PATH, clean_data, get_xy, load_raw,   # noqa: E402
                           split_data)
from train import PARAMS_PATH, save_model, train_model, tune  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--skip-tune", action="store_true")
    args = parser.parse_args()

    print("1/4 Cleaning data")
    raw = load_raw()
    CLEAN_PATH.parent.mkdir(parents=True, exist_ok=True)
    clean_data(raw).to_csv(CLEAN_PATH, index=False)

    print("2/4 Splitting into train and test")
    X, y = get_xy(raw)
    X_train, X_test, y_train, y_test = split_data(X, y)

    study = None
    if args.skip_tune and PARAMS_PATH.exists():
        print("3/4 Using saved settings")
        params = json.loads(PARAMS_PATH.read_text())
    else:
        print(f"3/4 Tuning with Optuna ({args.trials} trials)")
        study = tune(X_train, y_train, n_trials=args.trials)
        params = study.best_params
        print("    best settings:", params)

    model = train_model(X_train, y_train, params)
    save_model(model, params)

    print("4/4 Evaluating")
    print(evaluate_model(model, X_train, y_train, X_test, y_test).to_string(index=False))
    save_plots(model, X_test, y_test, study)
    print("Done. Model: models/regression_model.pkl | Results: reports/")


if __name__ == "__main__":
    main()
