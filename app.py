"""Streamlit deployment for Crop Recommendation Using Machine Learning."""
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import joblib

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "crop_recommendation_model.pkl"
DATA_PATH = ROOT / "dataset" / "Crop recommendation dataset.csv"

st.set_page_config(page_title="Crop Recommendation System", page_icon="🌱", layout="centered")
st.title("🌱 Crop Recommendation System")
st.write("Enter soil, climate, nutrient and farming details to get a crop recommendation.")

if not MODEL_PATH.exists():
    st.error("Trained model not found. Run `python train_model.py` from the project folder first.")
    st.stop()

model = joblib.load(MODEL_PATH)
data = pd.read_csv(DATA_PATH) if DATA_PATH.exists() else None

def options(col, fallback):
    if data is not None and col in data.columns:
        return sorted(data[col].dropna().astype(str).unique().tolist())
    return fallback

soil_options = options("SOIL", ["Alluvial soil", "Loamy soil", "Clay soil"])
season_options = options("SEASON", ["kharif", "rabi", "summer", "zaid"])
water_options = options("WATER_SOURCE", ["irrigated", "rainfed"])
months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

with st.form("crop_inputs"):
    st.subheader("Soil and growing conditions")
    c1, c2 = st.columns(2)
    with c1:
        soil = st.selectbox("Soil type", soil_options)
        season = st.selectbox("Season", season_options)
        water_source = st.selectbox("Water source", water_options)
        soil_ph = st.number_input("Soil pH", min_value=0.0, max_value=14.0, value=6.5, step=0.1)
        soil_ph_high = st.number_input("Maximum soil pH", min_value=0.0, max_value=14.0, value=8.0, step=0.1)
        temp = st.number_input("Temperature", value=28.0, step=0.1)
        max_temp = st.number_input("Maximum temperature", value=40.0, step=0.1)
    with c2:
        crop_duration = st.number_input("Crop duration (days)", min_value=1.0, value=120.0, step=1.0)
        crop_duration_max = st.number_input("Maximum crop duration (days)", min_value=1.0, value=150.0, step=1.0)
        water_required = st.number_input("Water required", min_value=0.0, value=1000.0, step=10.0)
        water_required_max = st.number_input("Maximum water required", min_value=0.0, value=2500.0, step=10.0)
        humidity = st.number_input("Relative humidity", min_value=0.0, max_value=100.0, value=65.0, step=0.5)
        humidity_max = st.number_input("Maximum relative humidity", min_value=0.0, max_value=100.0, value=80.0, step=0.5)
    st.subheader("Nutrient values")
    n1, n2, n3 = st.columns(3)
    with n1:
        nitrogen = st.number_input("Nitrogen (N)", min_value=0.0, value=50.0)
        nitrogen_max = st.number_input("Maximum N", min_value=0.0, value=100.0)
    with n2:
        phosphorus = st.number_input("Phosphorus (P)", min_value=0.0, value=30.0)
        phosphorus_max = st.number_input("Maximum P", min_value=0.0, value=60.0)
    with n3:
        potassium = st.number_input("Potassium (K)", min_value=0.0, value=30.0)
        potassium_max = st.number_input("Maximum K", min_value=0.0, value=60.0)
    st.subheader("Sowing and harvesting")
    m1, m2 = st.columns(2)
    with m1:
        sown = st.selectbox("Sowing month", months, index=5)
    with m2:
        harvested = st.selectbox("Harvesting month", months, index=8)
    submitted = st.form_submit_button("Recommend Crop", type="primary", use_container_width=True)

if submitted:
    month_num = {m: i + 1 for i, m in enumerate(months)}
    sm, hm = month_num[sown], month_num[harvested]
    row = pd.DataFrame([{
        "SOIL_PH": soil_ph,
        "SOIL_PH_HIGH": soil_ph_high,
        "CROPDURATION": crop_duration,
        "CROPDURATION_MAX": crop_duration_max,
        "TEMP": temp,
        "MAX_TEMP": max_temp,
        "WATERREQUIRED": water_required,
        "WATERREQUIRED_MAX": water_required_max,
        "RELATIVE_HUMIDITY": humidity,
        "RELATIVE_HUMIDITY_MAX": humidity_max,
        "N": nitrogen, "N_MAX": nitrogen_max,
        "P": phosphorus, "P_MAX": phosphorus_max,
        "K": potassium, "K_MAX": potassium_max,
        "SOWN_SIN": np.sin(2 * np.pi * sm / 12),
        "SOWN_COS": np.cos(2 * np.pi * sm / 12),
        "HARVESTED_SIN": np.sin(2 * np.pi * hm / 12),
        "HARVESTED_COS": np.cos(2 * np.pi * hm / 12),
        "SOIL": soil, "SEASON": season, "WATER_SOURCE": water_source
    }])
    prediction = model.predict(row)[0]
    st.success(f"Recommended crop: **{str(prediction).title()}**")
    st.caption("This result is a machine-learning prediction based on the supplied dataset and inputs. Consider local agricultural guidance before making planting decisions.")
