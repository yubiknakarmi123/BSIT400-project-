"""Step 4: use the saved model on new houses.

    python src/predict.py                 # predicts one example house
    python src/predict.py new_houses.csv  # predicts every row of a CSV
The CSV needs the 9 original columns (median_house_value is not needed).
"""
import sys

import pandas as pd

from preprocessing import TARGET, add_features, clean_data
from train import load_model

EXAMPLE = {"longitude": -122.23, "latitude": 37.88, "housing_median_age": 41,
           "total_rooms": 880, "total_bedrooms": 129, "population": 322,
           "households": 126, "median_income": 8.3252, "ocean_proximity": "NEAR BAY"}


def predict(df):
    """Apply the same cleaning and feature steps as training, then predict."""
    df = df.copy()
    if TARGET not in df:
        df[TARGET] = 0.0                  # placeholder so the shared helpers work
    X = add_features(clean_data(df)).drop(columns=[TARGET])
    return load_model().predict(X)


if __name__ == "__main__":
    data = pd.read_csv(sys.argv[1]) if len(sys.argv) > 1 else pd.DataFrame([EXAMPLE])
    for price in predict(data):
        print(f"Predicted median house value: ${price:,.0f}")
