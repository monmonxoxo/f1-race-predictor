"""
app.py - الواجهة (GUI) بتاعت المشروع باستخدام Streamlit.   شغّليها:  streamlit run app.py
"""
import pandas as pd
import streamlit as st

import os

from model_utils import DATA_DIR, DATA_PATH, load_data, predict, train_models

st.set_page_config(page_title="F1 Race Result Predictor", page_icon="🏎️", layout="centered")

# شوية CSS بسيط لشكل F1 (خط أحمر + عناوين بالخط المائل)
st.markdown("""
<style>
h1, h2, h3 {font-style: italic; letter-spacing: 1px;}
.f1-bar {height: 6px; background: linear-gradient(90deg,#E10600 0%,#E10600 70%,#222 100%);
         border-radius: 3px; margin-bottom: 18px;}
</style>
<div class="f1-bar"></div>
""", unsafe_allow_html=True)

st.title("🏎️ F1 Race Result Predictor")
st.caption("Linear Regression → final position  |  Logistic Regression → podium chance")


if not os.path.exists(DATA_PATH):
    st.error(f"ملف الداتا مش موجود: {DATA_PATH}\n\nشغّلي `python prepare_data.py` الأول (بعد ما تحطي ملفات Kaggle في data/raw).")
    st.stop()


@st.cache_resource
def get_models():
    df = load_data()
    lin, log = train_models(df)
    return df, lin, log


df, lin_model, log_model = get_models()

drivers = sorted(df["driver"].unique())
teams = sorted(df["team"].unique())

st.subheader("🏁 Set up the race")
driver = st.selectbox("Driver", drivers)

# الفريق الافتراضي = آخر فريق سواق ليه الدرايفر ده في الداتا
last_team = df[df["driver"] == driver].iloc[-1]["team"]
team = st.selectbox("Team", teams, index=teams.index(last_team), key=f"team_{driver}")

grid = st.slider("Grid position (starting spot)", 1, 20, 1)

if st.button("🚦 Predict!", use_container_width=True):
    pos, prob = predict(lin_model, log_model, driver, team, grid)

    c1, c2 = st.columns(2)
    c1.metric("Predicted finish (Linear Regression)", f"P{pos}")
    c2.metric("Podium probability (Logistic Regression)", f"{prob:.0%}")
    st.progress(min(max(prob, 0.0), 1.0))

    if prob >= 0.5:   # الـ threshold = 0.5 زي المحاضرة
        st.success(f"🏆 {driver} is predicted to finish on the PODIUM!")
    else:
        st.info(f"{driver} is not expected to reach the podium (probability < 50%).")

with st.expander("📊 Model performance (train/test split experiments)"):
    try:
        st.write("**Linear Regression**")
        st.dataframe(pd.read_csv(os.path.join(DATA_DIR, "results_linear.csv")), hide_index=True)
        st.write("**Logistic Regression**")
        st.dataframe(pd.read_csv(os.path.join(DATA_DIR, "results_logistic.csv")), hide_index=True)
    except FileNotFoundError:
        st.write("Run `python train.py` first to generate the results.")

st.caption("Educational project • Data: Kaggle – Formula 1 World Championship")
