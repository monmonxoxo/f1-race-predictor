"""
train.py  -  تدريب + تقييم + تجربة نسب Train/Test مختلفة.   شغّليه:  python train.py
"""
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error,
                             mean_squared_error, precision_score, r2_score,
                             recall_score)
from sklearn.model_selection import train_test_split

import os

from model_utils import DATA_DIR, FEATURES, load_data, make_linear_model, make_logistic_model

df = load_data()
print("Shape:", df.shape, "| missing:", int(df.isna().sum().sum()))
X = df[FEATURES]

rows_lin, rows_log = [], []
for test_size in [0.1, 0.2, 0.3, 0.4, 0.5]:
    # ---------- Linear Regression ----------
    X_tr, X_te, y_tr, y_te = train_test_split(X, df["final_position"],
                                              test_size=test_size, random_state=42)
    lin = make_linear_model().fit(X_tr, y_tr)
    pred = lin.predict(X_te)
    mse = mean_squared_error(y_te, pred)
    rows_lin.append({"test_size": test_size, "R2": r2_score(y_te, pred),
                     "MAE": mean_absolute_error(y_te, pred),
                     "MSE": mse, "RMSE": float(np.sqrt(mse))})

    # ---------- Logistic Regression ----------
    X_tr, X_te, y_tr, y_te = train_test_split(X, df["podium"], test_size=test_size,
                                              random_state=42, stratify=df["podium"])
    log = make_logistic_model().fit(X_tr, y_tr)
    pred = log.predict(X_te)
    rows_log.append({"test_size": test_size,
                     "Accuracy": accuracy_score(y_te, pred),
                     "Precision": precision_score(y_te, pred, zero_division=0),
                     "Recall": recall_score(y_te, pred, zero_division=0),
                     "F1": f1_score(y_te, pred, zero_division=0)})

lin_df = pd.DataFrame(rows_lin).round(3)
log_df = pd.DataFrame(rows_log).round(3)
print("\n=== Linear Regression (final position) ===\n", lin_df.to_string(index=False))
print("\n=== Logistic Regression (podium) ===\n", log_df.to_string(index=False))

lin_df.to_csv(os.path.join(DATA_DIR, "results_linear.csv"), index=False)
log_df.to_csv(os.path.join(DATA_DIR, "results_logistic.csv"), index=False)
