"""
CoreFlood Lab — Centrifuge (Phase 4, Step 4.1).

Forward simulation of a multi-speed drainage centrifuge experiment: the
core spins at a schedule of speeds, the denser wetting phase is pushed
out through the outer face, and the produced volume is recorded against
time, as the laboratory camera does.

Fluids, kr model and residual saturations come from the Two-Phase page,
so one set of saturation functions serves both experiments (the setup
that simultaneous matching of core-flood and centrifuge data needs).
The capillary pressure model is set here, since it is what this
experiment measures. The solver is utils/centrifuge_solver.py.
"""

import copy
import json
import math

import numpy as np
import pandas as pd
import streamlit as st

from utils.ui import inject_shared_css, render_header
from utils.kr_models import get_model_class, KR_MODEL_CHOICES
from utils.pc_models import pc_models_for_process, get_pc_model_class
from utils.phases import get_all_phases
from utils.plotting import show_chart
from utils.centrifuge_solver import (
    run_centrifuge, check_inputs, equilibrium_profile, inlet_pc_mbar,
    production_at,
)
from utils.centrifuge_plots import build_production_chart, \
    build_profile_chart, build_pc_interpretation_chart
from utils.centrifuge_pc import (
    METHODS, average_to_inlet, points_from_production, fit_pc_model,
    pc_curve, true_inlet_saturation, forbes_factor,
)

st.set_page_config(
    page_title="CoreFlood Lab — Centrifuge",
    page_icon="🛢️",
    layout="wide",
    initial_sidebar_state="expanded",
)
from utils.maintenance import maintenance_gate
maintenance_gate()

inject_shared_css()
render_header("CoreFlood Lab — Centrifuge")

st.markdown(
    '<div class="info-box">A core plug full of the wetting phase spins in '
    'a centrifuge. The spinning pushes the denser wetting phase out '
    'through the <b>outer face</b> and draws the lighter phase in through '
    'the <b>inner face</b>. At each speed the flow slows down until '
    'capillary and centrifugal forces balance; then the speed is raised. '
    'The produced volume against time is what the laboratory records. '
    'Capillary pressure is zero at the outer face (the Hassler–Brunner '
    'condition).</div>',
    unsafe_allow_html=True,
)


# -- Fluids, kr and residuals from the Two-Phase page -------------------------
def _default_phase(all_phases, name):
    b = all_phases[name]
    return {"name": name, "type": b["type"],
            "density_kg_m3": b["density_kg_m3"],
            "viscosity_cP": b["viscosity_cP"]}


def _default_inputs():
    all_phases = get_all_phases()
    model_name = KR_MODEL_CHOICES[0]
    mc = get_model_class(model_name)
    D_cm = 3.8
    return {
        "process_type": "drainage",
        "injected": _default_phase(all_phases, "H2"),
        "displaced": _default_phase(all_phases, "Brine (3% NaCl)"),
        "S_inj_r": 0.0, "S_disp_r": 0.20,
        "kr": {"model": model_name, "params": dict(mc.defaults)},
        "pc": {"enabled": False,
               "model": pc_models_for_process("drainage")[0], "params": {}},
        "core": {"L_cm": 10.0, "D_cm": D_cm,
                 "A_cm2": math.pi * D_cm ** 2 / 4.0,
                 "phi": 0.20, "k_mD": 100.0},
        "operating": {"q_ml_min": 1.0, "P_back_bar": 1.0,
                      "t_total_min": 60.0},
        "numerical": {"N_cells": 40},
    }


tp_inputs = st.session_state.get("tp_inputs")
if tp_inputs is None:
    tp_inputs = _default_inputs()
    st.markdown(
        '<div class="warn-box">Using a default case — no Two-Phase '
        'session found. Open the <b>Two-Phase</b> page in this session to '
        'set your own fluids, kr model and residual saturations.</div>',
        unsafe_allow_html=True)

inj, disp = tp_inputs["injected"], tp_inputs["displaced"]
kr_params = tp_inputs["kr"]["params"]
params_str = ", ".join(f"<b>{n}</b>=<code>{v:.4g}</code>"
                       for n, v in kr_params.items())
st.markdown(
    f'<div class="metric-card">'
    f'<b>Enters (inner face):</b> {inj["name"]} · ρ <code>'
    f'{inj["density_kg_m3"]:g}</code> kg/m³ · μ <code>'
    f'{inj["viscosity_cP"]:g}</code> cP<br>'
    f'<b>Produced (outer face):</b> {disp["name"]} · ρ <code>'
    f'{disp["density_kg_m3"]:g}</code> kg/m³ · μ <code>'
    f'{disp["viscosity_cP"]:g}</code> cP<br>'
    f'<b>kr model:</b> <code>{tp_inputs["kr"]["model"]}</code> · '
    f'{params_str} · <b>S<sub>r,inj</sub></b> <code>'
    f'{tp_inputs["S_inj_r"]:g}</code> · <b>S<sub>r,disp</sub></b> <code>'
    f'{tp_inputs["S_disp_r"]:g}</code><br>'
    f'<span style="color:#6B7785">Set on the Two-Phase page, so the same '
    f'fluids and kr curves serve the core flood and the centrifuge.</span>'
    f'</div>', unsafe_allow_html=True)

# -- 1. Core and rotor ---------------------------------------------------------
st.markdown('<div class="section-label">▌ 1 · CORE AND ROTOR</div>',
            unsafe_allow_html=True)
tp_core = tp_inputs["core"]
c1, c2, c3, c4, c5 = st.columns(5)
with c1:
    L_cm = st.number_input("Core length L [cm]", 0.5, 30.0, 5.0, 0.1,
                           key="cf_L", format="%.2f")
with c2:
    D_cm = st.number_input("Diameter D [cm]", 0.5, 15.0,
                           float(tp_core["D_cm"]), 0.1, key="cf_D",
                           format="%.2f")
with c3:
    phi = st.number_input("Porosity φ [-]", 0.01, 0.6,
                          float(tp_core["phi"]), 0.01, key="cf_phi",
                          format="%.3f")
with c4:
    k_mD = st.number_input("Permeability k [mD]", 0.001, 1e5,
                           float(tp_core["k_mD"]), 10.0, key="cf_k",
                           format="%g")
with c5:
    r2_cm = st.number_input(
        "Outer radius r₂ [cm]", 1.0, 100.0, 13.0, 0.5, key="cf_r2",
        format="%.2f",
        help="Distance from the rotation axis to the outer face of the "
             "core. The inner face is at r₁ = r₂ − L.")
A_cm2 = math.pi * D_cm ** 2 / 4.0
r1_cm = r2_cm - L_cm
PV_ml = phi * A_cm2 * L_cm
st.caption(f"Inner face at r₁ = {r1_cm:.2f} cm · pore volume "
           f"{PV_ml:.2f} ml. The plug defaults to the Two-Phase core's "
           f"rock (φ, k); centrifuge plugs are usually shorter than "
           f"core-flood plugs.")

# -- 2. Capillary pressure -----------------------------------------------------
st.markdown('<div class="section-label">▌ 2 · CAPILLARY PRESSURE</div>',
            unsafe_allow_html=True)
pc_choices = pc_models_for_process("drainage")
tp_pc = tp_inputs["pc"]
pc_default = (tp_pc["model"] if tp_pc["enabled"]
              and tp_pc["model"] in pc_choices else pc_choices[0])
pc_model = st.selectbox(
    "Capillary pressure model", pc_choices,
    index=pc_choices.index(pc_default), key="cf_pc_model",
    help="The curve the centrifuge measures. Prefilled from the "
         "Two-Phase page when capillary pressure is on there.")
pc_cls = get_pc_model_class(pc_model)
pc_params = {}
cols = st.columns(max(1, len(pc_cls.parameter_names)))
for i, name in enumerate(pc_cls.parameter_names):
    disp_cfg = pc_cls.param_display[name]
    lo, hi = pc_cls.parameter_bounds[name]
    start = (tp_pc["params"].get(name, pc_cls.defaults[name])
             if tp_pc["enabled"] and tp_pc["model"] == pc_model
             else pc_cls.defaults[name])
    with cols[i]:
        pc_params[name] = st.number_input(
            disp_cfg["label"], float(lo), float(hi), float(start),
            float(disp_cfg["step"]), key=f"cf_pc_{pc_model}_{name}",
            format=disp_cfg["fmt"], help=disp_cfg["help"])

# -- 3. Speed schedule ---------------------------------------------------------
st.markdown('<div class="section-label">▌ 3 · SPEED SCHEDULE</div>',
            unsafe_allow_html=True)
DEFAULT_SCHEDULE = pd.DataFrame({
    "Speed [rpm]": [500.0, 1000.0, 1500.0, 2500.0, 4000.0],
    "Duration [h]": [3.0, 3.0, 3.0, 3.0, 3.0],
})
sched_df = st.data_editor(
    DEFAULT_SCHEDULE, num_rows="dynamic", key="cf_schedule",
    hide_index=True,
    column_config={
        "Speed [rpm]": st.column_config.NumberColumn(
            min_value=1.0, max_value=50000.0, step=50.0, format="%g"),
        "Duration [h]": st.column_config.NumberColumn(
            min_value=0.01, max_value=500.0, step=0.5, format="%g"),
    })
sched_df = sched_df.dropna()
schedule = [{"rpm": float(r["Speed [rpm]"]), "hours": float(r["Duration [h]"])}
            for _, r in sched_df.iterrows()]

with st.expander("Numerical settings", expanded=False):
    n_cells = st.number_input(
        "Grid cells along the core", 10, 200, 40, 10, key="cf_cells",
        help="40 cells put the equilibrium saturation within about 0.002 "
             "of the analytical value; 160 within 0.0001. Run time grows "
             "roughly with the square of the cell count.")

cf_inputs = copy.deepcopy({k: tp_inputs[k] for k in
                           ("injected", "displaced", "S_inj_r", "S_disp_r",
                            "kr")})
cf_inputs.update({
    "process_type": "drainage",
    "pc": {"enabled": True, "model": pc_model, "params": pc_params},
    "core": {"L_cm": L_cm, "D_cm": D_cm, "A_cm2": A_cm2, "phi": phi,
             "k_mD": k_mD},
    "rotor": {"r_outer_cm": r2_cm},
    "schedule": schedule,
    "numerical": {"N_cells": int(n_cells)},
})

problems = check_inputs(cf_inputs)
if tp_inputs.get("process_type", "drainage") != "drainage":
    problems.insert(0, "The Two-Phase page is set to imbibition. This page "
                       "simulates drainage only so far, so it uses the "
                       "phases as a drainage pair.")

# Design preview: what each speed should reach at equilibrium.
if not [p for p in problems if "denser" in p or "radius" in p]:
    rho_w, rho_n = disp["density_kg_m3"], inj["density_kg_m3"]
    rows = []
    for s in schedule:
        _, _, sw_eq = equilibrium_profile(cf_inputs, s["rpm"])
        rows.append({
            "Speed [rpm]": s["rpm"],
            "Pc at inner face [mbar]": inlet_pc_mbar(
                s["rpm"], r1_cm, r2_cm, rho_w, rho_n),
            "Average S_w at equilibrium": sw_eq,
            "Produced at equilibrium [ml]":
                (1.0 - tp_inputs["S_inj_r"] - sw_eq) * PV_ml,
        })
    if rows:
        st.caption("At equilibrium each speed sets the capillary pressure "
                   "at the inner face to ½·Δρ·ω²·(r₂² − r₁²). Analytical "
                   "values for this schedule and Pc curve:")
        st.dataframe(pd.DataFrame(rows), hide_index=True,
                     column_config={c: st.column_config.NumberColumn(
                         format="%.4g") for c in rows[0]})

for p in problems:
    st.markdown(f'<div class="warn-box">{p}</div>', unsafe_allow_html=True)

# -- Run, or interpret -------------------------------------------------------
tab_sim, tab_pc = st.tabs(["Simulate the experiment",
                           "Capillary pressure from equilibrium data"])

fingerprint = json.dumps(cf_inputs, sort_keys=True, default=str)
saved = st.session_state.get("cf_result")
res = saved[1] if (saved and saved[0] == fingerprint) else None


def show_simulation(res):
    # -- Results -------------------------------------------------------------------
    st.markdown('<div class="section-label">▌ RESULTS</div>',
                unsafe_allow_html=True)
    last = res["steps"][-1]
    st.markdown(
        f'<div class="metric-card"><b>Produced:</b> <code>'
        f'{last["prod_sim_ml"]:.3f}</code> ml of <code>{res["PV_ml"]:.2f}'
        f'</code> ml pore volume · <b>final average S<sub>w</sub>:</b> <code>'
        f'{last["Sw_avg_sim"]:.4f}</code> · <b>run time:</b> <code>'
        f'{res["wall_s"]:.2f} s</code> · {res["n_steps"]} time steps<br>'
        f'<span style="color:#6B7785">Volume balance (outflow minus '
        f'saturation change): {res["mass_balance_ml"]:.1e} ml</span></div>',
        unsafe_allow_html=True)

    show_chart(build_production_chart(res), height=460)
    st.caption("Dashed red: the volume each speed would produce at full "
               "equilibrium, from the Pc curve alone. The simulated curve "
               "approaches it if the step is long enough.")

    st.markdown('<div class="section-label">▌ EQUILIBRIUM CHECK</div>',
                unsafe_allow_html=True)
    rows = []
    for s in res["steps"]:
        t_end, h = s["t_end_h"], s["hours"]
        tail = float(production_at(res, t_end)
                     - production_at(res, t_end - 0.1 * h))
        rows.append({
            "Speed [rpm]": s["rpm"],
            "Pc at inner face [mbar]": s["pc_inlet_mbar"],
            "Average S_w, simulated": s["Sw_avg_sim"],
            "Average S_w, equilibrium": s["Sw_avg_eq"],
            "Difference": s["Sw_avg_sim"] - s["Sw_avg_eq"],
            "Still to come [ml]": s["prod_eq_ml"] - s["prod_sim_ml"],
            "Rate at end of step [ml/h]": max(tail, 0.0) / (0.1 * h),
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True,
                 column_config={c: st.column_config.NumberColumn(format="%.4g")
                                for c in rows[0]})
    st.caption("At equilibrium the saturation depends only on the Pc curve, "
               "not on kr or viscosities, so the simulated and analytical "
               "averages agree once production has stopped; what is left is "
               "grid error, which shrinks with more cells. Near the residual "
               "saturation the wetting phase barely flows, so the last part "
               "comes out very slowly: the rate can look negligible while "
               "'Still to come' is not. Laboratories stop each speed on a "
               "rate threshold, so measured equilibrium volumes carry this "
               "shortfall.")

    eq_profiles = [equilibrium_profile(cf_inputs, s["rpm"])[:2]
                   for s in res["steps"]]
    show_chart(build_profile_chart(res, eq_profiles), height=490)

    csv = pd.DataFrame({"time_h": res["t_h"], "speed_rpm": res["rpm_t"],
                        "produced_ml": res["prod_ml"], "Sw_avg": res["Sw_avg"]})
    st.download_button("⬇  Download production record (.csv)",
                       data=csv.to_csv(index=False).encode("utf-8"),
                       file_name="centrifuge_production.csv", mime="text/csv",
                       key="cf_dl")

def show_pc_interpretation(res):
    st.markdown(
        '<div class="info-box">Each speed gives the capillary pressure at '
        'the inner face exactly, Pc₁ = ½·Δρ·ω²·(r₂² − r₁²), but only the '
        '<b>average</b> saturation of the plug. The Pc curve needs the '
        'saturation <b>at the inner face</b>. Three standard ways to get '
        'it: the Hassler–Brunner (1945) and Forbes (1994) formulas, which '
        'correct the average with its slope, and a model fit that '
        'reproduces every measured average through the exact '
        'equilibrium integral.</div>', unsafe_allow_html=True)

    src = st.radio("Data", ["Simulated run (end of each speed)",
                            "Measured data"],
                   key="pcx_src", horizontal=True)
    rho_w, rho_n = disp["density_kg_m3"], inj["density_kg_m3"]
    sw_init = 1.0 - tp_inputs["S_inj_r"]
    truth_cf = None
    if src.startswith("Simulated"):
        if res is None:
            st.caption("Run the simulation in the other tab first, or "
                       "choose measured data.")
            return
        rpm = np.array([s["rpm"] for s in res["steps"]])
        prod = np.array([s["prod_sim_ml"] for s in res["steps"]])
        noise = st.number_input(
            "Reading error on each produced volume [ml]", 0.0, 1.0, 0.0,
            0.01, key="pcx_noise", format="%.3f",
            help="Standard deviation of Gaussian noise added to each "
                 "simulated volume, like a camera reading. 0 uses the "
                 "simulated volumes as they are.")
        if noise > 0:
            prod = prod + np.random.default_rng(0).normal(0, noise,
                                                          prod.size)
        truth_cf = cf_inputs
        st.caption("Volumes at the end of each speed of the simulation. "
                   "Where a speed had not reached equilibrium, the "
                   "interpretation inherits that shortfall, as it would "
                   "in the laboratory.")
    else:
        start = pd.DataFrame({
            "Speed [rpm]": [s["rpm"] for s in schedule],
            "Produced [ml]": ([s["prod_sim_ml"] for s in res["steps"]]
                              if res is not None
                              and len(res["steps"]) == len(schedule)
                              else [np.nan] * len(schedule)),
        })
        st.caption("Cumulative produced volume at the end of each speed "
                   "(equilibrium). The plug geometry, densities and "
                   "initial saturation come from the sections above.")
        df = st.data_editor(start, num_rows="dynamic", key="pcx_table",
                            hide_index=True).dropna()
        rpm = df["Speed [rpm]"].to_numpy(float)
        prod = df["Produced [ml]"].to_numpy(float)

    order = np.argsort(rpm)
    rpm, prod = rpm[order], prod[order]
    if rpm.size < 3:
        st.caption("At least three speeds are needed.")
        return
    pc1, sw_avg = points_from_production(rpm, prod, PV_ml, sw_init,
                                         r1_cm, r2_cm, rho_w, rho_n)

    c1, c2 = st.columns(2)
    with c1:
        fit_model = st.selectbox("Model to fit", pc_choices,
                                 index=pc_choices.index(pc_model),
                                 key="pcx_model")
    with c2:
        fit_swr = st.checkbox(
            "Fit the irreducible saturation S_wr too", value=True,
            key="pcx_swr",
            help="The centrifuge is the usual source of S_wr, so it is "
                 "normally fitted. Untick to keep the Two-Phase value.")

    key = json.dumps([rpm.tolist(), prod.tolist(), fit_model, fit_swr,
                      r1_cm, r2_cm, PV_ml, rho_w, rho_n, sw_init,
                      truth_cf is not None and fingerprint],
                     default=str)
    stored = st.session_state.get("pcx_result")
    out = stored[1] if stored and stored[0] == key else None
    if st.button("▶  Interpret capillary pressure", type="primary",
                 key="pcx_run"):
        with st.spinner("Fitting…"):
            inlet = {m: average_to_inlet(pc1, sw_avg, r1_cm, r2_cm, m)
                     for m in METHODS}
            fit = fit_pc_model(cf_inputs, rpm, sw_avg, fit_model,
                               fit_swr=fit_swr)
            out = {"inlet": inlet, "fit": fit}
            st.session_state["pcx_result"] = (key, out)
    if out is None:
        return

    fit, inlet = out["fit"], out["inlet"]
    if not fit.get("success", False) and "params" not in fit:
        st.error(f"The model fit failed: {fit.get('message')}")
        return
    def sym(model, n):
        cfg = get_pc_model_class(model).param_display.get(n, {})
        return cfg.get("symbol", n)

    p_txt = ", ".join(f"<b>{sym(fit_model, n)}</b> = <code>{v:.4g}</code>"
                      for n, v in fit["params"].items())
    truth_txt = ""
    if truth_cf is not None:
        tp_ = truth_cf["pc"]["params"]
        truth_txt = (f'<br><span style="color:#6B7785">Simulation input: '
                     f'{truth_cf["pc"]["model"]}, ' + ", ".join(
                         f"{sym(truth_cf['pc']['model'], n)} = {v:.4g}"
                         for n, v in tp_.items())
                     + f', S<sub>wr</sub> = {truth_cf["S_disp_r"]:.4g}'
                     f'</span>')
    st.markdown(
        f'<div class="metric-card"><b>Model fit:</b> {fit_model} · '
        f'{p_txt} · <b>S<sub>wr</sub></b> = <code>{fit["S_wr"]:.4f}</code> · '
        f'RMS misfit <code>{fit["rmse"]:.4f}</code> in average '
        f'S<sub>w</sub>{truth_txt}</div>', unsafe_allow_html=True)

    s_fit = true_inlet_saturation(fit["cf"], pc1)
    table = {"Speed [rpm]": rpm, "Pc₁ [mbar]": pc1,
             "Average S_w": sw_avg}
    for m in METHODS:
        table[f"Inlet S_w, {m}"] = inlet[m]
    table["Inlet S_w, model fit"] = s_fit
    if truth_cf is not None:
        s_true = true_inlet_saturation(truth_cf, pc1)
        table["Inlet S_w, true"] = s_true
        for m in METHODS:
            table[f"Error, {m}"] = inlet[m] - s_true
        table["Error, model fit"] = s_fit - s_true
    st.dataframe(pd.DataFrame(table), hide_index=True,
                 column_config={c: st.column_config.NumberColumn(
                     format="%.4g") for c in table})

    show_chart(build_pc_interpretation_chart(
        pc1, sw_avg, inlet, fit_curve=pc_curve(fit["cf"]),
        true_curve=pc_curve(truth_cf) if truth_cf is not None else None),
        height=500)
    st.caption(
        f"Hassler–Brunner assumes the core is short next to its distance "
        f"from the axis; here r₁/r₂ = {r1_cm / r2_cm:.3f}, so it reads too "
        f"low. Forbes scales the same slope term by "
        f"{forbes_factor(r1_cm, r2_cm):.3f}, which is exact when S_w is "
        f"linear in Pc over the plug. Both need the slope of the data, so "
        f"they are rough near the entry pressure and with few speeds "
        f"(laboratories use 10–15). The model fit needs no slope but "
        f"forces the curve into the model's shape.")


with tab_sim:
    run = st.button("▶  Run centrifuge simulation", type="primary",
                    key="cf_run", disabled=bool(check_inputs(cf_inputs)))
    if run:
        with st.spinner("Spinning the core…"):
            import time
            t0 = time.perf_counter()
            try:
                res = run_centrifuge(cf_inputs)
                res["wall_s"] = time.perf_counter() - t0
                st.session_state["cf_result"] = (fingerprint, res)
            except Exception as e:
                res = None
                st.error(f"The simulation failed: {e}")
    if res is not None:
        show_simulation(res)
    elif saved and saved[0] != fingerprint:
        st.caption("Inputs changed since the last run. Press Run to update.")

with tab_pc:
    show_pc_interpretation(res)