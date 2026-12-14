"""Step 1 of the pipeline: get the data ready for the model.

load_raw -> clean_data -> add_features -> split -> build_preprocessor
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# ---- Paths and column names -------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "dataset.csv"
CLEAN_PATH = ROOT / "data" / "processed" / "cleaned_data.csv"

TARGET = "median_house_value"          # what we want to predict
CATEGORY = ["ocean_proximity"]         # the one text column
NEW_FEATURES = ["rooms_per_household", "bedrooms_per_room", "population_per_household"]


def load_raw():
    """Read the original, untouched CSV."""
    return pd.read_csv(RAW_PATH)


def clean_data(df):
    """Remove duplicate rows and tidy the text column.

    Missing values are NOT filled here. They are filled later inside the model
    pipeline, using only the training data, so the test data stays unseen.
    """
    df = df.drop_duplicates().reset_index(drop=True)
    df["ocean_proximity"] = df["ocean_proximity"].str.strip().str.upper()
    return df


def add_features(df):
    """Create 3 ratio columns. Ratios say more about a house than block totals."""
    df = df.copy()
    df["rooms_per_household"] = df["total_rooms"] / df["households"]
    df["bedrooms_per_room"] = df["total_bedrooms"] / df["total_rooms"]
    df["population_per_household"] = df["population"] / df["households"]
    return df.replace([np.inf, -np.inf], np.nan)


def get_xy(df):
    """Clean + add features, then separate inputs (X) from the target (y)."""
    df = add_features(clean_data(df))
    return df.drop(columns=[TARGET]), df[TARGET]


def split_data(X, y):
    """80% of rows for training, 20% kept aside for the final test."""
    return train_test_split(X, y, test_size=0.2, random_state=42)


def build_preprocessor(X):
    """Numbers: fill gaps with the median.  Text: fill gaps, then one-hot encode."""
    numbers = [c for c in X.columns if c not in CATEGORY]
    text = Pipeline([
        ("fill", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer(
        [("numbers", SimpleImputer(strategy="median"), numbers),
         ("text", text, CATEGORY)],
        verbose_feature_names_out=False,
    )
