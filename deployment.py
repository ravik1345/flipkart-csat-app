from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent
ARTIFACT_PATH = ROOT_DIR / "artifacts" / "flipkart_xgb_csat.pkl"


artifacts = joblib.load(ARTIFACT_PATH)
scaler = artifacts["scaler"]
encoder = artifacts["encoder"]
model = artifacts["model"]
skewed_col = artifacts["skewed_col"]
normal_num_col = artifacts["normal_num_col"]
cat_cols = artifacts["cat_cols"]
dropdown_options = artifacts["dropdown_options"]

st.title("Flipkart Customer Dissatisfaction Risk Predictor")
st.write("Flags support tickets at risk of a low CSAT rating (1-3) before survey dispatch.")

col1, col2 = st.columns(2)
with col1:
    response_mins = st.number_input("Response Time (Minutes)", min_value=0.0, value=15.0)
with col2:
    reported_hours = st.slider("Hour Issue Reported (0-23)", 0, 23, 14)

user_inputs = {
    "response_time_mins": response_mins,
    "reported_hours": reported_hours,
}

cat_left, cat_right = st.columns(2)
for idx, col in enumerate(cat_cols):
    target_col = cat_left if idx % 2 == 0 else cat_right
    with target_col:
        user_inputs[col] = st.selectbox(col, dropdown_options[col])

threshold = st.slider(
    "Escalation Alert Threshold",
    min_value=0.30,
    max_value=0.80,
    value=float(artifacts.get("threshold", 0.55)),
    step=0.05,
)

if st.button("Check Dissatisfaction Risk"):
    input_df = pd.DataFrame([user_inputs])

    x_log = np.log1p(input_df[skewed_col])
    x_num = scaler.transform(np.hstack([x_log, input_df[normal_num_col]]))
    x_cat = encoder.transform(input_df[cat_cols])
    x_ready = hstack([x_num, x_cat])

    risk_prob = float(model.predict_proba(x_ready)[0][1])

    st.metric("Dissatisfaction Risk (CSAT 1-3)", f"{risk_prob * 100:.1f}%")
    if risk_prob >= threshold:
        st.error("Action Needed: Flag ticket for priority supervisor follow-up.")
    else:
        st.success("Likely Satisfied (CSAT 4-5): Standard workflow is sufficient.")
