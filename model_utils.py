"""
model_utils.py  -  كل منطق الموديلات في مكان واحد (بيستخدمه train.py و app.py)
"""
import os

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# مسار مطلق: بيدوّر على الداتا جنب الملف نفسه مهما كان مكان تشغيل الأمر
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
DATA_PATH = os.path.join(DATA_DIR, "f1_small.csv")

NUMERIC_FEATURES = ["grid"]                 # مكان بداية السباق
CATEGORY_FEATURES = ["driver", "team"]      # اسم الدرايفر والفريق (نصوص)
FEATURES = NUMERIC_FEATURES + CATEGORY_FEATURES


def load_data(path=DATA_PATH):
    return pd.read_csv(path)


def make_preprocessor():
    """يحوّل الداتا لأرقام: grid بيتعمله Scaling، والنصوص بتتحول One-Hot."""
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORY_FEATURES),
    ])


def make_linear_model():
    # Linear Regression: بيتنبأ بالترتيب النهائي (رقم)
    return Pipeline([("prep", make_preprocessor()), ("model", LinearRegression())])


def make_logistic_model():
    # Logistic Regression: بيتنبأ باحتمال إن الدرايفر يطلع على البوديوم (0 أو 1)
    return Pipeline([("prep", make_preprocessor()),
                     ("model", LogisticRegression(max_iter=1000))])


def train_models(df):
    """يدرّب الموديلين على كل الداتا (للتطبيق)."""
    X = df[FEATURES]
    lin = make_linear_model().fit(X, df["final_position"])
    log = make_logistic_model().fit(X, df["podium"])
    return lin, log


def predict(lin, log, driver, team, grid):
    row = pd.DataFrame([{"grid": grid, "driver": driver, "team": team}])
    pos = float(lin.predict(row)[0])
    pos = min(max(round(pos), 1), 20)        # الترتيب لازم يبقى بين 1 و 20
    prob = float(log.predict_proba(row)[0][1])  # احتمال الكلاس 1 (podium)
    return pos, prob
