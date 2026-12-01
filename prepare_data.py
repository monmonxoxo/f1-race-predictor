"""
prepare_data.py  -  بياخد ملفات Kaggle الكبيرة ويطلّع منها CSV صغير واحد.
شغّليه مرة واحدة:   python prepare_data.py
المطلوب في فولدر data/raw/ : results.csv, races.csv, drivers.csv, constructors.csv
"""
import pandas as pd

import os

BASE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(BASE, "data", "raw") + os.sep
YEARS = [2022, 2023, 2024]      # جزء صغير: 3 مواسم بس (الفرق ثابتة تقريبا)

results = pd.read_csv(RAW + "results.csv")
races = pd.read_csv(RAW + "races.csv")[["raceId", "year", "name"]]
drivers = pd.read_csv(RAW + "drivers.csv")
teams = pd.read_csv(RAW + "constructors.csv")[["constructorId", "name"]]

# 1) ندمج الجداول (زي JOIN) علشان نبدّل الأرقام (IDs) بأسماء
df = (results.merge(races, on="raceId")
             .merge(drivers, on="driverId")
             .merge(teams, on="constructorId", suffixes=("_race", "_team")))

# 2) نختار الجزء الصغير (المواسم المطلوبة)
df = df[df["year"].isin(YEARS)].copy()

if df.empty:
    raise SystemExit("مفيش داتا للمواسم دي! أقصى موسم في الملف = %d. غيّري YEARS فوق." % races["year"].max())

# 3) نعمل الأعمدة اللي محتاجينها بأسماء بسيطة
df["driver"] = df["forename"] + " " + df["surname"]
df["team"] = df["name_team"]
df["race"] = df["name_race"]
df["final_position"] = df["positionOrder"]          # الترتيب النهائي (الـ Target بتاع Linear)
df["podium"] = (df["final_position"] <= 3).astype(int)  # 1 = منصة، 0 = لأ (الـ Target بتاع Logistic)

# 4) Preprocessing: grid = 0 معناها بدأ من الـ pit lane -> نعتبرها آخر مكان (20)
df.loc[df["grid"] == 0, "grid"] = 20

# 5) نحتفظ بالأعمدة المهمة ونشيل أي missing
df = df[["year", "race", "driver", "team", "grid", "final_position", "podium"]].dropna()

df.to_csv(os.path.join(BASE, "data", "f1_small.csv"), index=False)
print("Saved data/f1_small.csv ->", df.shape)
print(df.head())
