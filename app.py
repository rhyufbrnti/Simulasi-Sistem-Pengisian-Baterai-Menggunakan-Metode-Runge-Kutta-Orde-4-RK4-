import json
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from rk4_core import run_simulation


st.set_page_config(page_title="TA-10 RK4 Battery Simulation", layout="wide")

# --- Simple CSS for the right panel
st.markdown(
    """
    <style>
    .info-box {
        background-color: #B0E0E6;
        padding: 20px;
        border-radius: 12px;
        border: 1px solid #90c3d4;
        width: 100%;
        box-sizing: border-box;
    }
    </style>
    """,
    unsafe_allow_html=True
)

st.title("Simulasi Sistem Dinamis Pengisian Baterai (RK4) - TA-10")
st.write(
    "Aplikasi ini mensimulasikan dinamika energi baterai menggunakan metode Runge-Kutta Orde 4 (RK4) "
    "dan membandingkannya dengan data asli."
)

# --- Load data
@st.cache_data
def load_data():
    return pd.read_csv("data/df_sim_ready.csv")

def load_best_params():
    with open("best_params.json", "r") as f:
        return json.load(f)

df_sim = load_data()
best_params = load_best_params()

# Sidebar controls
st.sidebar.header("Parameter Model")
eta_ch = st.sidebar.slider("η_ch (Charging Efficiency)", 0.50, 1.00, float(best_params["eta_ch"]), 0.01)
eta_inv = st.sidebar.slider("η_inv (Inverter Efficiency)", 0.50, 1.00, float(best_params["eta_inv"]), 0.01)
P_load_kw = st.sidebar.slider("P_load (kW)", 0.05, 1.00, float(best_params["P_load_kw"]), 0.01)
E_max = st.sidebar.slider("E_max (kWh)", 1.0, 20.0, float(best_params["E_max"]), 0.5)

st.sidebar.markdown("---")
run_btn = st.sidebar.button("Run Simulation")

# --- Run simulation (auto-run first time)
if run_btn or "last_run" not in st.session_state:
    E_sim, error = run_simulation(
        df_sim=df_sim,
        eta_ch=eta_ch,
        eta_inv=eta_inv,
        P_load_kw=P_load_kw,
        E_max=E_max
    )
    st.session_state["E_sim"] = E_sim
    st.session_state["rmse"] = error
    st.session_state["last_run"] = True

# --- Read results from session
E_data = df_sim["battery_kwh"].values
E_sim = st.session_state.get("E_sim", None)
error = st.session_state.get("rmse", None)
rmse_text = f"{error:.4f}" if error is not None else "-"

# Main view layout
col1, col2 = st.columns([2, 1])

with col2:
    st.subheader("🔧 Panel Informasi Sistem")

    st.markdown("**Info Dataset**")
    st.write(f"Jumlah data: {len(df_sim)} baris")
    st.write("Kolom yang digunakan:")
    st.write("- AC_POWER (kW)")
    st.write("- battery_kwh (kWh)")
    st.write("- dt (jam)")

    st.markdown("---")

    st.markdown("**Parameter Saat Ini**")
    st.write(f"η_ch = {eta_ch:.2f}")
    st.write(f"η_inv = {eta_inv:.2f}")
    st.write(f"P_load = {P_load_kw:.2f} kW")
    st.write(f"E_max = {E_max:.1f} kWh")

    st.markdown("---")

    st.markdown("**Hasil Evaluasi**")
    if error is not None:
        st.metric(label="RMSE", value=f"{error:.4f}")
    else:
        st.write("RMSE belum dihitung")


with col1:
    st.subheader("Overlay Plot: Data Asli vs Simulasi RK4")

    fig = plt.figure(figsize=(12, 5))
    plt.scatter(range(len(E_data)), E_data, s=8, label="Data Asli (battery_kwh)")
    if E_sim is not None:
        plt.plot(E_sim, label="Simulasi RK4")
    plt.xlabel("Index waktu (tiap langkah = 1 menit)")
    plt.ylabel("Energi baterai (kWh)")
    plt.title("Perbandingan Data Asli dan Simulasi RK4")
    plt.grid(True)
    plt.legend()
    st.pyplot(fig)
