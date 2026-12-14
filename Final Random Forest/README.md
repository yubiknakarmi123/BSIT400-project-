# California Housing Price Prediction

Predicts the **median house value** of a California census block with a **Random Forest**,
tuned automatically with **Optuna**.

## Run it
```bash
pip install -r requirements.txt
python main.py                      # clean -> tune -> train -> evaluate -> save (about 4 minutes)
python src/predict.py               # predict one example house
python src/predict.py new_data.csv  # predict every row of a CSV
```
Options: `--trials 50` for a more thorough Optuna search, `--skip-tune` to reuse saved settings.

## Results (20% test set, never seen during training)
| Metric | Train | Test | Test 95% confidence interval |
|---|---|---|---|
| RMSE (average error, $) | 25,513 | 48,655 | 46,401 - 50,777 |
| MAE ($) | 16,195 | 31,895 | 30,708 - 33,026 |
| R² | 0.951 | 0.819 | 0.804 - 0.834 |

The model explains about 82% of the variation in prices and is typically off by roughly $32,000.
It does better on training data than on test data, which means it overfits a little.
The source data caps prices at $500,001, which limits accuracy for the most expensive blocks.

## How it works, in plain English
1. **Clean:** remove duplicate rows and tidy the text.
2. **Add features:** create rooms, bedrooms and people *per household*, which describe a house better than block totals.
3. **Split:** 80% of rows to learn from, 20% kept aside as an honest exam.
4. **Prepare:** fill missing numbers with the median and turn `ocean_proximity` into 0/1 columns (learned from training data only).
5. **Tune:** Optuna tries 20 different Random Forest settings, scoring each with 3-fold cross-validation, and keeps the best.
6. **Train and test:** fit the final forest, score it on the held-out 20%, and put a confidence interval around the score.

A Random Forest is many decision trees, each trained on a random sample of rows and columns, whose predictions are averaged.

## What each part does
| Path | Purpose |
|---|---|
| `data/raw/dataset.csv` | Original data, never edited |
| `data/processed/cleaned_data.csv` | Data after cleaning (duplicates removed, text tidied) |
| `notebooks/01_data_understanding.ipynb` | First look: size, columns, missing values |
| `notebooks/02_data_cleaning.ipynb` | Runs the cleaning and saves `cleaned_data.csv` |
| `notebooks/03_eda.ipynb` | Charts that show which columns drive price |
| `notebooks/04_model_training.ipynb` | Optuna tuning, training, evaluation and a sample prediction |
| `src/preprocessing.py` | Loading, cleaning, new features, train/test split, missing-value and encoding steps |
| `src/train.py` | Optuna search, final training, saving/loading the model |
| `src/evaluate.py` | RMSE, MAE, R², bootstrap confidence intervals, and the charts |
| `src/predict.py` | Predicts prices for new houses using the saved model |
| `models/regression_model.pkl` | The trained model (`best_params.json` next to it holds the Optuna settings) |
| `reports/model_results.csv` | Train/test scores with confidence intervals |
| `reports/figures/` | Charts: EDA, predicted vs actual, errors, feature importance, Optuna progress |
| `main.py` | Runs the whole pipeline with one command |
| `requirements.txt` | Python packages needed |
| `.gitignore` | Files Git should skip (caches, virtual environments, checkpoints) |

## Tools used
| Tool | Purpose |
|---|---|
| Pandas / NumPy | Load and clean data, build features, calculate metrics |
| scikit-learn | Random Forest, train/test split, cross-validation, imputing, one-hot encoding, pipeline |
| Optuna | Hyperparameter tuning (finds the best Random Forest settings) |
| Bootstrap resampling | Confidence intervals for the test scores; each tree in the forest is also trained on a bootstrap sample of rows |
| Joblib | Save and load the model |
| Matplotlib / Seaborn | Charts |
| Jupyter | Step-by-step notebooks |

## Notes
- `models/regression_model.pkl` is about 42 MB. That is fine for Git, but add it to `.gitignore` if you prefer to regenerate it with `python main.py`.
- Notebook 04 repeats the work of `main.py` and gives the same results.
