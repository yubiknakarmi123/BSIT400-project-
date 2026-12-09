
if __package__:
    from .models import make_model
else:
    from models import make_model


def train_xgboost(X_train, y_train, params):
    model = make_model(**params)
    model.fit(X_train, y_train, verbose=False)
    return model