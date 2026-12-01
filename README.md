# 🏎️ F1 Race Result Predictor

A small machine-learning project that predicts a Formula 1 driver's **final finishing position** (Linear Regression) and the **probability of a podium finish** (Logistic Regression) from grid position, driver and team.


### 🚀 Live Demo

[**Click here to try the Formula One Race Predictor**](https://f1-race-predictor-xzxtkrjjwgpappvdevypoej.streamlit.app/)


- **Data:** [Formula 1 World Championship](https://www.kaggle.com/datasets/rohanrao/formula-1-world-championship-1950-2020) on Kaggle (a small slice: seasons 2022–2024)
- **Models:** scikit-learn `LinearRegression` and `LogisticRegression`
- **Metrics:** R², MAE, MSE, RMSE (linear) · Accuracy, Precision, Recall, F1 (logistic)
- **UI:** Streamlit

## Run it

```bash
pip install -r requirements.txt
python prepare_data.py   # needs the 4 Kaggle CSVs in data/raw/
python train.py          # train/test split experiments
streamlit run app.py
```

## Files

| File | Purpose |
|---|---|
| `prepare_data.py` | merge Kaggle CSVs, select seasons, preprocessing → `data/f1_small.csv` |
| `model_utils.py` | preprocessing pipeline + both models |
| `train.py` | evaluation and different train/test split ratios |
| `app.py` | Streamlit interface |

from an F1 lover to another :)
