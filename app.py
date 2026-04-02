import streamlit as st
import pandas as pd
import time
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

@st.cache_resource
def load_model():
    try:
        model_path = "disaster_model"
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForCausalLM.from_pretrained(model_path)
        return model, tokenizer, True
    except:
        return None, None, False

ai_model, ai_tokenizer, is_model_loaded = load_model()

st.set_page_config(page_title="Flood System", page_icon="🌧️", layout="wide")

st.markdown("""<style>
.main { background-color: #0e1117; }
h1, h2, h3 { color: #ffffff; }
</style>""", unsafe_allow_html=True)

def predict_flood_risk(rainfall, water_level, humidity):
    if is_model_loaded:
        prompt = f"Rainfall: {rainfall}mm, Water Level: {water_level}m, Humidity: {humidity}%. Will there be a flood?"
        inputs = ai_tokenizer(prompt, return_tensors="pt")
        outputs = ai_model.generate(**inputs, max_new_tokens=50)
        answer = ai_tokenizer.decode(outputs[0], skip_special_tokens=True)
        if "yes" in answer.lower() or "high" in answer.lower():
            return "HIGH RISK 🚨", answer, 90
        else:
            return "LOW RISK ✅", answer, 20
    else:
        risk_score = (rainfall * 0.5) + (water_level * 10) + (humidity * 0.2)
        if risk_score > 150:
            return "HIGH RISK 🚨", "Extreme flooding expected.", risk_score
        elif risk_score > 80:
            return "MODERATE RISK ⚠️", "Water levels rising.", risk_score
        else:
            return "LOW RISK ✅", "Conditions are normal.", risk_score

with st.sidebar:
    st.title("Control Panel")
    rainfall = st.slider("Rainfall (mm)", 0.0, 500.0, 50.0)
    water_level = st.slider("Water Level (m)", 0.0, 15.0, 2.5)
    humidity = st.slider("Humidity (%)", 0, 100, 60)
    temperature = st.slider("Temperature (°C)", 10, 50, 30)
    predict_btn = st.button("Run Prediction", type="primary")

st.title("Flood Prediction & Disaster Monitoring")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Rainfall", f"{rainfall} mm")
col2.metric("Water Level", f"{water_level} m")
col3.metric("Humidity", f"{humidity} %")
col4.metric("Temperature", f"{temperature} °C")

if predict_btn:
    with st.spinner('Analyzing...'):
        time.sleep(2)
        risk_status, warning_msg, score = predict_flood_risk(rainfall, water_level, humidity)
        if "HIGH" in risk_status:
            st.error(f"{risk_status}\n{warning_msg}")
        elif "MODERATE" in risk_status:
            st.warning(f"{risk_status}\n{warning_msg}")
        else:
            st.success(f"{risk_status}\n{warning_msg}")
        st.progress(min(int(score), 100), text=f"Risk Score: {int(score)}/100")
else:
    st.info("Sidebar mein values daalein aur button dabayein.")

col_graph1, col_graph2 = st.columns(2)
with col_graph1:
    st.subheader("Water Level Trend")
    days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    st.line_chart(pd.DataFrame({"Level": [1.2, 1.8, 2.5, water_level, 3.1, 2.9, water_level]}, index=days))
with col_graph2:
    st.subheader("Rainfall Trend")
    st.bar_chart(pd.DataFrame({"Rain": [10, 45, 80, rainfall, 120, 60, rainfall]}, index=days))