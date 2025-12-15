# rk4_core.py
# Core functions for RK4 simulation (no plotting, ready for deployment)

import numpy as np


def battery_ode(i, E, P_pv_kw, eta_ch, P_load_kw, eta_inv):
    """
    ODE model for battery energy (kWh):
    dE/dt = eta_ch * P_pv(t) - P_load/eta_inv

    Parameters
    ----------
    i : int
        Time index (discrete)
    E : float
        Current battery energy (kWh)
    P_pv_kw : np.ndarray
        PV power input array (kW)
    eta_ch : float
        Charging efficiency (0..1)
    P_load_kw : float
        Constant load power (kW)
    eta_inv : float
        Inverter efficiency (0..1)

    Returns
    -------
    float
        dE/dt (kWh per hour) == kW
    """
    P_in = eta_ch * P_pv_kw[i]
    P_out = P_load_kw / eta_inv
    return P_in - P_out


def rk4_solver(E0, dt, P_pv_kw, eta_ch, P_load_kw, eta_inv, E_max):
    """
    Manual RK4 solver for single-state ODE (battery energy E in kWh).

    Parameters
    ----------
    E0 : float
        Initial energy (kWh)
    dt : float
        Step size in hours
    P_pv_kw : np.ndarray
        PV power input array (kW)
    eta_ch : float
        Charging efficiency
    P_load_kw : float
        Constant load (kW)
    eta_inv : float
        Inverter efficiency
    E_max : float
        Battery capacity (kWh)

    Returns
    -------
    np.ndarray
        Simulated battery energy over time (kWh)
    """
    n = len(P_pv_kw)
    E = np.zeros(n, dtype=float)
    E[0] = float(E0)

    h = float(dt)

    for i in range(n - 1):
        y = E[i]

        k1 = battery_ode(i, y, P_pv_kw, eta_ch, P_load_kw, eta_inv)
        k2 = battery_ode(i, y + 0.5 * h * k1, P_pv_kw, eta_ch, P_load_kw, eta_inv)
        k3 = battery_ode(i, y + 0.5 * h * k2, P_pv_kw, eta_ch, P_load_kw, eta_inv)
        k4 = battery_ode(i, y + h * k3, P_pv_kw, eta_ch, P_load_kw, eta_inv)

        y_next = y + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

        # Physical bounds
        if y_next < 0:
            y_next = 0.0
        elif y_next > E_max:
            y_next = float(E_max)

        E[i + 1] = y_next

    return E


def rmse(y_true, y_pred):
    """
    Root Mean Square Error.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def run_simulation(df_sim, eta_ch, eta_inv, P_load_kw, E_max,
                   pv_col="AC_POWER", energy_col="battery_kwh", dt_col="dt"):
    """
    Main helper for deployment:
    - reads PV input, dt, and energy data from df_sim
    - runs RK4
    - returns (E_sim, rmse_value)

    Assumptions:
    - pv_col is already in kW
    - dt_col in hours
    """
    P_pv_kw = df_sim[pv_col].values.astype(float)
    E_data = df_sim[energy_col].values.astype(float)

    dt = float(df_sim[dt_col].iloc[0])
    E0 = float(E_data[0])

    E_sim = rk4_solver(
        E0=E0,
        dt=dt,
        P_pv_kw=P_pv_kw,
        eta_ch=float(eta_ch),
        P_load_kw=float(P_load_kw),
        eta_inv=float(eta_inv),
        E_max=float(E_max),
    )

    error = rmse(E_data, E_sim)
    return E_sim, error
