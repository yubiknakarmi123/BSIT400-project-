from pathlib import Path


SEED = 42
PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
PLOTS_DIR = PROJECT_ROOT / "plots"
TUNED_PATH = ARTIFACTS_DIR / "xgboost_tuned_params.json"
MODEL_PATH = ARTIFACTS_DIR / "xgboost_model.json"
METRICS_PATH = ARTIFACTS_DIR / "test_metrics.json"
