import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor

# ---------------- LOAD & TRAIN MODELS ---------------- #

@st.cache_resource
def train_models():
    df = pd.read_csv("converted_file.csv")
    df.columns = df.columns.str.strip()

    df = df.rename(columns={
        'Thrust (kgf)': 'Thrust',
        'Rotation speed (rpm)': 'RPM',
        'Voltage (V)': 'Voltage',
        'Current (A)': 'Current',
        'propeller size(diameter)': 'Diameter',
        'propeller size(pitch)': 'Pitch',
        'motor kv': 'KV'
    })

    df = df[['RPM', 'Diameter', 'Pitch', 'Voltage', 'Current', 'KV', 'Thrust']]
    df = df.apply(pd.to_numeric, errors='coerce')
    df = df.dropna()

    # -------- ELECTRICAL -------- #
    X_elec = df[['Voltage', 'Current', 'KV']]
    y_elec = df['RPM']

    elec_model = RandomForestRegressor(n_estimators=200, max_depth=10)
    elec_model.fit(X_elec, y_elec)

    # -------- AERO -------- #
    df['n'] = df['RPM'] / 60
    df['D'] = df['Diameter'] * 0.0254
    df['n2D4'] = (df['n']**2) * (df['D']**4)

    X_aero = df[['RPM', 'Diameter', 'Pitch', 'n2D4']]
    y_aero = df['Thrust']

    aero_model = RandomForestRegressor(n_estimators=300, max_depth=10)
    aero_model.fit(X_aero, y_aero)

    return elec_model, aero_model

elec_model, aero_model = train_models()

# ---------------- UI ---------------- #

st.title("🚁 Drone Thrust Prediction App")

st.sidebar.header("Input Parameters")

voltage = st.sidebar.number_input("Voltage (V)", value=20.0)
current = st.sidebar.number_input("Current (A)", value=40.0)
kv = st.sidebar.number_input("Motor KV", value=1000.0)
diameter = st.sidebar.number_input("Prop Diameter (inch)", value=20.0)
pitch = st.sidebar.number_input("Prop Pitch", value=4.5)

# ---------------- PREDICTION ---------------- #

def predict(voltage, current, kv, diameter, pitch):

    # Electrical
    elec_input = pd.DataFrame([{
        'Voltage': voltage,
        'Current': current,
        'KV': kv
    }])

    rpm = elec_model.predict(elec_input)[0]

    # Aero
    n = rpm / 60
    D = diameter * 0.0254
    n2D4 = (n**2) * (D**4)

    aero_input = pd.DataFrame([{
        'RPM': rpm,
        'Diameter': diameter,
        'Pitch': pitch,
        'n2D4': n2D4
    }])

    thrust = aero_model.predict(aero_input)[0]

    return rpm, thrust

if st.button("Predict"):
    rpm, thrust = predict(voltage, current, kv, diameter, pitch)

    st.success(f"Predicted RPM: {rpm:.2f}")
    st.success(f"Predicted Thrust: {thrust:.2f} kgf")
    st.success(f"Thrust in Newton: {thrust*9.81:.2f} N")