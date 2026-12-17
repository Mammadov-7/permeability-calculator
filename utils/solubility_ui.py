"""
Two-Phase page readout: how much of the gas dissolves in the brine at
the run's back-pressure and temperature (Duan-type models,
utils/solubility.py), and the switch that lets the simulator dissolve
the injected gas (utils/twophase_solver.py, "dissolution" block).
"""

import re

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from utils.plotting import COLOR_AXIS, COLOR_INJ, _apply_layout, show_chart
from utils.solubility import MODELS, nacl_molality

M_GAS = {"CO2": 44.0095e-3, "H2": 2.01588e-3}       # kg/mol
V_STD = 8.314462618 * 288.15 / 101325.0              # m^3/mol at 15 °C, 1 atm
_GAS_TOKENS = {"CO2": ("co2", "carbondioxide", "carbon dioxide"),
               "H2": ("h2", "hydrogen")}


def gas_key(phase):
    """'CO2' / 'H2' if this phase is a gas we have a model for."""
    names = [str(phase.get(k, "")).lower().replace("₂", "2")
             for k in ("name", "coolprop_name", "gerg_component")]
    for key, toks in _GAS_TOKENS.items():
        for n in names:
            if n.strip() in toks or re.fullmatch(rf"{toks[0]}\b.*", n):
                return key
    return None


def is_aqueous(phase):
    n = str(phase.get("name", "")).lower()
    return "brine" in n or "water" in n or "nacl" in n


def nacl_percent_from_name(name):
    m = re.search(r"(\d+(?:\.\d+)?)\s*%\s*nacl", str(name).lower())
    return float(m.group(1)) if m else 0.0


def gas_molar_density(phase, p_bar, T_K):
    """mol/m^3 of the pure gas at P, T (reference equation, else ideal)."""
    name = phase.get("coolprop_name")
    if name:
        try:
            from CoolProp.CoolProp import PropsSI
            return float(PropsSI("Dmolar", "P", p_bar * 1e5, "T", T_K,
                                 name))
        except Exception:
            pass
    return p_bar * 1e5 / (8.314462618 * T_K)


def show_solubility(injected, displaced, p_bar, T_K,
                    process_type="drainage"):
    """
    Show the readout. Returns the solver's "dissolution" block (dict
    with enabled, c_sat_mol_m3, rho_gas_mol_m3, gas) or None.
    """
    pair = [(gas_key(injected), displaced), (gas_key(displaced), injected)]
    gas, water = next(((g, w) for g, w in pair if g and is_aqueous(w)),
                      (None, None))
    if gas is None:
        return None
    model = MODELS[gas]
    with st.expander(f"Gas solubility in the brine ({gas}, Duan-type "
                     f"model)", expanded=False):
        w_pct = st.number_input(
            "NaCl in the brine [wt%]", 0.0, 26.0,
            nacl_percent_from_name(water["name"]), 0.5,
            key="tp_sol_nacl", format="%g",
            help="Read from the brine's name when it states a NaCl "
                 "percentage; change it if the brine differs.")
        m_nacl = nacl_molality(w_pct / 100.0)
        T_lo, T_hi = model["T_K"]
        P_lo, P_hi = model["P_bar"]
        out = []
        if not T_lo <= T_K <= T_hi:
            out.append(f"temperature {T_K - 273.15:.1f} °C")
        if not P_lo <= p_bar <= P_hi:
            out.append(f"pressure {p_bar:g} bar")
        if m_nacl > model["m"][1]:
            out.append(f"salinity {m_nacl:.2f} mol/kg")
        if out:
            st.markdown(
                f'<div class="warn-box">Outside the range the model was '
                f'fitted to ({", ".join(out)}); the values below are an '
                f'extrapolation.</div>', unsafe_allow_html=True)
        try:
            m = model["fn"](T_K, p_bar, m_nacl)
        except Exception as e:
            st.caption(f"Could not evaluate the model: {e}")
            return None
        x = m / (m + 2.0 * m_nacl + 1.0 / 18.01528e-3)
        rho_b = float(water.get("density_kg_m3", 1000.0))
        kg_water_per_m3 = rho_b * (1.0 - w_pct / 100.0)
        rs = m * kg_water_per_m3 * V_STD            # std m3 gas / m3 brine
        st.markdown(
            f'<div class="metric-card"><b>Dissolved {gas}:</b> <code>'
            f'{m:.4g}</code> mol/kg water · mole fraction <code>{x:.3g}'
            f'</code> · <code>{rs:.3g}</code> m³ of gas (15 °C, 1 atm) per '
            f'm³ of brine · <code>{m * M_GAS[gas] * 1000:.3g}</code> g per '
            f'kg water<br><span style="color:#6B7785">{model["name"]}, at '
            f'{p_bar:g} bar and {T_K - 273.15:.1f} °C, NaCl '
            f'{m_nacl:.3f} mol/kg.</span></div>', unsafe_allow_html=True)

        P = np.linspace(max(P_lo, 1.0), max(2.0 * p_bar, 100.0), 120)
        P = P[P <= P_hi]
        y_b = [model["fn"](T_K, p, m_nacl) for p in P]
        y_w = [model["fn"](T_K, p, 0.0) for p in P]
        fig = go.Figure([
            go.Scatter(x=P, y=y_w, mode="lines", name="pure water",
                       line=dict(color=COLOR_AXIS, width=1.6, dash="dot")),
            go.Scatter(x=P, y=y_b, mode="lines",
                       name=f"brine ({w_pct:g} wt% NaCl)",
                       line=dict(color=COLOR_INJ, width=2.6)),
            go.Scatter(x=[p_bar], y=[m], mode="markers",
                       name="back-pressure",
                       marker=dict(color="#DC2626", size=9)),
        ])
        _apply_layout(fig, "Pressure  [bar]",
                      f"{gas} solubility  [mol/kg water]",
                      (float(P[0]), float(P[-1])),
                      (0.0, max(max(y_w), m) * 1.08),
                      f"{gas} solubility at {T_K - 273.15:.1f} °C",
                      showlegend=True, height=360)
        fig.update_layout(legend=dict(x=0.02, y=0.98, xanchor="left",
                                      yanchor="top"))
        show_chart(fig, height=380)
        st.caption("Salt lowers solubility (salting-out).")

        can = gas_key(injected) == gas and process_type == "drainage"
        on = st.checkbox(
            "Let the injected gas dissolve in the brine during the "
            "simulation", value=False, key="tp_diss_on", disabled=not can,
            help="Black-oil 'dissolved gas in brine', as in OPM Flow's "
                 "CO2STORE (DISGASW): gas reaching brine below saturation "
                 "dissolves at once, up to the solubility above; that gas "
                 "volume leaves the flow. Uses the solubility and the gas "
                 "density at back-pressure and temperature. Drainage with "
                 "the gas injected only.")
        if not can:
            st.caption("Dissolution in the simulator needs drainage with "
                       "the gas as the injected phase.")
            return None
        rho_g = gas_molar_density(injected, p_bar, T_K)
        c_sat = m * kg_water_per_m3
        if on:
            st.caption(
                f"In the simulation: {c_sat:.4g} mol per m³ of brine "
                f"dissolves; the gas holds {rho_g:.4g} mol per m³. Each "
                f"volume of brine the gas sweeps takes up "
                f"{c_sat / rho_g:.3g} volumes of gas.")
        return {"enabled": bool(on), "gas": gas,
                "c_sat_mol_m3": float(c_sat),
                "rho_gas_mol_m3": float(rho_g)}