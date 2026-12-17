"""
Two-Phase page readout: how much of the gas dissolves in the brine at
the run's back-pressure and temperature (Duan-type models,
utils/solubility.py). Display only — the flow simulator does not yet
transfer gas between the phases.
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


def show_solubility(injected, displaced, p_bar, T_K):
    pair = [(gas_key(injected), displaced), (gas_key(displaced), injected)]
    gas, water = next(((g, w) for g, w in pair if g and is_aqueous(w)),
                      (None, None))
    if gas is None:
        return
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
            return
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
        st.caption(
            "Salt lowers solubility (salting-out). The flow simulator does "
            "not move gas between the phases yet; dissolution in the "
            "simulator is the next step.")