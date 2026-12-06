from sklearn.model_selection import train_test_split
from sklearn.datasets import fetch_california_housing

if __package__:
    from .constraints import SEED
else:
    from constraints import SEED

X, y = fetch_california_housing(return_X_y=True, as_frame=True)

X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.25, random_state=SEED)