from xgboost import XGBRegressor
import numpy as np
from sklearn.metrics import mean_squared_error

if __package__:
    from .constraints import SEED
else:
    from constraints import SEED


def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))

def make_model(**params):
    return XGBRegressor(eval_metric="rmse", random_state=SEED, n_jobs=-1, **params)