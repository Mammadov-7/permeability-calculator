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
    build_profile_chart, build_pc_interpretation_chart, build_curve_chart, \
    imbibition_pc_range
from utils.centrifuge_fit import (
    parameter_table, get_value, set_value, synthetic_measurements,
    equilibrium_start, fit_production, SWR_KEY,
)
from utils.twophase import make_kr_functions
from utils.centrifuge_pc import (
    METHODS, average_to_inlet, points_from_production, fit_pc_model,
    pc_curve, true_inlet_saturation, forbes_factor, experiment_frame,
    wetting_saturation,
)

from utils.maintenance import maintenance_gate
maintenance_gate()

from utils.studio import parameter_label, validate_record
render_header("CoreFlood Lab — Centrifuge")

with st.expander("Experiment principle and boundary conditions"):
    st.markdown(
        '<div class="info-box">A core plug spins in a centrifuge at a schedule '
        'of speeds; at each speed the flow slows until capillary and '
        'centrifugal forces balance, then the speed is raised. The produced '
        'volume against time is what the laboratory records.<br>'
        '<b>Drainage</b> (set on the Two-Phase page): the plug starts full of '
        'the denser wetting phase, which leaves through the <b>outer face</b> '
        'while the lighter phase enters at the inner face; Pc = 0 at the '
        'outer face (Hassler–Brunner).<br>'
        '<b>Imbibition</b> (forced imbibition): the denser wetting phase enters '
        'through the outer face and the lighter phase leaves through the '
        '<b>inner face</b>, where Pc = 0; the speeds measure the negative '
        'branch of the Pc curve.</div>',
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
    f'<b>Enters ({"outer" if tp_inputs.get("process_type", "drainage") == "imbibition" else "inner"} face):</b> {inj["name"]} · ρ <code>'
    f'{inj["density_kg_m3"]:g}</code> kg/m³ · μ <code>'
    f'{inj["viscosity_cP"]:g}</code> cP<br>'
    f'<b>Produced ({"inner" if tp_inputs.get("process_type", "drainage") == "imbibition" else "outer"} face):</b> {disp["name"]} · ρ <code>'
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
rotor,tab_sim,tab_pc,tab_hm=st.tabs(["Rotor & schedule","Simulation","Equilibrium Pc","Production match"])
with rotor:
    st.markdown('<div class="section-label">1 · CORE AND ROTOR</div>',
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
    st.markdown('<div class="section-label">2 · CAPILLARY PRESSURE</div>',
                unsafe_allow_html=True)
    process = tp_inputs.get("process_type", "drainage")
    pc_choices = pc_models_for_process(process)
    tp_pc = tp_inputs["pc"]
    if tp_pc["enabled"] and tp_pc["model"] in pc_choices:
        pc_default = tp_pc["model"]
    elif process == "imbibition" and "Skjaeveland" in pc_choices:
        pc_default = "Skjaeveland"    # has the negative branch imbibition measures
    else:
        pc_default = pc_choices[0]
    pc_model = st.selectbox(
        "Capillary pressure model", pc_choices,
        index=pc_choices.index(pc_default), key=f"cf_pc_model_{process}",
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
    st.markdown('<div class="section-label">3 · SPEED SCHEDULE</div>',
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
        "process_type": process,
        "pc": {"enabled": True, "model": pc_model, "params": pc_params},
        "core": {"L_cm": L_cm, "D_cm": D_cm, "A_cm2": A_cm2, "phi": phi,
                 "k_mD": k_mD},
        "rotor": {"r_outer_cm": r2_cm},
        "schedule": schedule,
        "numerical": {"N_cells": int(n_cells)},
    })

    problems = check_inputs(cf_inputs)
    frame = experiment_frame(cf_inputs)
    if frame["imb"] and pc_model != "Skjaeveland":
        st.markdown(
            '<div class="warn-box">This Pc model has no negative branch, so '
            'spinning cannot push in more of the wetting phase than spontaneous '
            'imbibition does. Forced imbibition needs a model with a negative '
            'branch, such as Skjaeveland.</div>', unsafe_allow_html=True)

    # Design preview: what each speed should reach at equilibrium.
    if not [p for p in problems if "denser" in p or "radius" in p]:
        rho_w, rho_n = frame["rho_w"], frame["rho_n"]
        rows = []
        for s in schedule:
            _, _, sw_eq = equilibrium_profile(cf_inputs, s["rpm"])
            rows.append({
                "Speed [rpm]": s["rpm"],
                f"Pc at {frame['face']} face [mbar]": inlet_pc_mbar(
                    s["rpm"], r1_cm, r2_cm, rho_w, rho_n, process),
                "Average S_w at equilibrium": sw_eq,
                "Produced at equilibrium [ml]":
                    abs(sw_eq - frame["sw_initial"]) * PV_ml,
            })
        if rows:
            st.caption(f"At equilibrium each speed sets the capillary pressure "
                       f"at the {frame['face']} face to "
                       f"{'−' if frame['imb'] else ''}½·Δρ·ω²·(r₂² − r₁²). "
                       f"Analytical values for this schedule and Pc curve:")
            st.dataframe(pd.DataFrame(rows), hide_index=True,
                         column_config={c: st.column_config.NumberColumn(
                             format="%.4g") for c in rows[0]})

    for p in problems:
        st.markdown(f'<div class="warn-box">{p}</div>', unsafe_allow_html=True)

    # -- Run, or interpret -------------------------------------------------------
fingerprint = json.dumps(cf_inputs, sort_keys=True, default=str)
saved = st.session_state.get("cf_result")
res = saved[1] if (saved and saved[0] == fingerprint) else None


def show_simulation(res):
    # -- Results -------------------------------------------------------------------
    st.markdown('<div class="section-label">RESULTS</div>',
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

    st.markdown('<div class="section-label">EQUILIBRIUM CHECK</div>',
                unsafe_allow_html=True)
    rows = []
    for s in res["steps"]:
        t_end, h = s["t_end_h"], s["hours"]
        tail = float(production_at(res, t_end)
                     - production_at(res, t_end - 0.1 * h))
        rows.append({
            "Speed [rpm]": s["rpm"],
            f"Pc at {frame['face']} face [mbar]": s["pc_inlet_mbar"],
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
    st.download_button("Download production record (.csv)",
                       data=csv.to_csv(index=False).encode("utf-8"),
                       file_name="centrifuge_production.csv", mime="text/csv",
                       key="cf_dl")

def show_pc_interpretation(res):
    st.markdown(
        '<div class="info-box">Each speed gives the capillary pressure at '
        'one face exactly (inner face in drainage, ½·Δρ·ω²·(r₂² − r₁²); '
        'outer face in imbibition, the same value negative), but only the '
        '<b>average</b> saturation of the plug. The Pc curve needs the '
        'saturation <b>at that face</b>. Three standard ways to get '
        'it: the Hassler–Brunner (1945) and Forbes (1994) formulas, which '
        'correct the average with its slope, and a model fit that '
        'reproduces every measured average through the exact '
        'equilibrium integral.</div>', unsafe_allow_html=True)

    src = st.radio("Data", ["Simulated run (end of each speed)",
                            "Measured data"],
                   key="pcx_src", horizontal=True)
    rho_w, rho_n = frame["rho_w"], frame["rho_n"]
    sw_init = frame["sw_initial"]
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
                                         r1_cm, r2_cm, rho_w, rho_n,
                                         process)

    c1, c2 = st.columns(2)
    with c1:
        fit_model = st.selectbox("Model to fit", pc_choices,
                                 index=pc_choices.index(pc_model),
                                 key="pcx_model")
    with c2:
        fit_swr = st.checkbox(
            f"Fit the {frame['end_long']} too", value=True,
            key="pcx_swr",
            help="The centrifuge is the usual source of this end point, "
                 "so it is "
                 "normally fitted. Untick to keep the Two-Phase value.")

    key = json.dumps([rpm.tolist(), prod.tolist(), fit_model, fit_swr,
                      r1_cm, r2_cm, PV_ml, rho_w, rho_n, sw_init,
                      truth_cf is not None and fingerprint],
                     default=str)
    stored = st.session_state.get("pcx_result")
    out = stored[1] if stored and stored[0] == key else None
    if st.button("Interpret capillary pressure", type="primary",
                 key="pcx_run"):
        with st.spinner("Fitting…"):
            inlet = {m: average_to_inlet(pc1, sw_avg, r1_cm, r2_cm, m,
                                         process)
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
                     + f', {frame["end_html"]} = {truth_cf["S_disp_r"]:.4g}'
                     f'</span>')
    st.markdown(
        f'<div class="metric-card"><b>Model fit:</b> {fit_model} · '
        f'{p_txt} · <b>{frame["end_html"]}</b> = <code>{fit["S_wr"]:.4f}</code> · '
        f'RMS misfit <code>{fit["rmse"]:.4f}</code> in average '
        f'S<sub>w</sub>{truth_txt}</div>', unsafe_allow_html=True)
    if fit.get("held"):
        st.caption(
            "A forced-imbibition centrifuge measures only the negative "
            "branch of the Pc curve. The spontaneous (positive) branch "
            f"parameters {', '.join(fit['held'])} are held at their input "
            "values; in the laboratory they come from a separate "
            "spontaneous imbibition test (Amott or USBM).")

    s_fit = true_inlet_saturation(fit["cf"], pc1)
    face = frame["face"]
    table = {"Speed [rpm]": rpm, f"Pc at {face} face [mbar]": pc1,
             "Average S_w": sw_avg}
    for m in METHODS:
        table[f"S_w at {face} face, {m}"] = inlet[m]
    table[f"S_w at {face} face, model fit"] = s_fit
    if truth_cf is not None:
        s_true = true_inlet_saturation(truth_cf, pc1)
        table[f"S_w at {face} face, true"] = s_true
        for m in METHODS:
            table[f"Error, {m}"] = inlet[m] - s_true
        table["Error, model fit"] = s_fit - s_true
    st.dataframe(pd.DataFrame(table), hide_index=True,
                 column_config={c: st.column_config.NumberColumn(
                     format="%.4g") for c in table})

    show_chart(build_pc_interpretation_chart(
        pc1, sw_avg, inlet, fit_curve=pc_curve(fit["cf"]),
        true_curve=pc_curve(truth_cf) if truth_cf is not None else None,
        y_log=not frame["imb"], face=face),
        height=500)
    st.caption(
        f"Hassler–Brunner assumes the core is short next to its distance "
        f"from the axis (here r₁/r₂ = {r1_cm / r2_cm:.3f}). Forbes scales "
        f"the same slope term by "
        f"{forbes_factor(r1_cm, r2_cm, process):.3f}, which is exact when S_w is "
        f"linear in Pc over the plug. Both need the slope of the data, so "
        f"they are rough near the entry pressure and with few speeds "
        f"(laboratories use 10–15). The model fit needs no slope but "
        f"forces the curve into the model's shape.")


def _param_label(key):
    """Readable name for a fittable parameter."""
    g, n = key
    if g == "swr":
        return frame["end_long"]
    if g == "pc":
        cfg = get_pc_model_class(cf_inputs["pc"]["model"]).param_display
        return "Pc · " + cfg.get(n, {}).get("label", n)
    kcls = get_model_class(cf_inputs["kr"]["model"])
    lab = kcls.param_display.get(n, {}).get("label", n)
    phase = (disp["name"] if n in getattr(kcls, "displaced_param_names", [])
             else inj["name"])
    return f"kr {phase} · {lab}"


def _kr_curves(cf, name, color, dash):
    kr_n, kr_w = make_kr_functions(cf)
    s_inj = np.linspace(cf["S_inj_r"], 1.0 - cf["S_disp_r"], 300)
    sw = wetting_saturation(cf, s_inj)
    return [
        {"x": sw, "y": kr_w(s_inj), "name": f"kr {disp['name']}, {name}",
         "color": color, "dash": dash},
        {"x": sw, "y": kr_n(s_inj), "name": f"kr {inj['name']}, {name}",
         "color": color, "dash": dash, "width": 1.2},
    ]


def show_history_match(res):
    st.markdown(
        '<div class="info-box">Fits the whole record of produced volume '
        'against time, all speeds at once. As in published centrifuge '
        'work (Cydarex/IFPEN, SCA2012-13), Pc and S<sub>wr</sub> start '
        'from the end-of-step volumes and the <b>displaced-phase kr</b> '
        'is fitted to the transient, with Pc refined at the same time. '
        'When the injected phase is far more mobile, as a gas is, '
        'production hardly depends on its kr, so it stays fixed by '
        'default.</div>', unsafe_allow_html=True)

    src = st.radio("Data", ["Synthetic, from the simulation",
                            "Measured (upload .csv)"],
                   key="hm_cf_src", horizontal=True)
    truth_cf = None
    if src.startswith("Synthetic"):
        if res is None:
            st.caption("Run the simulation in the first tab first, or "
                       "upload measured data.")
            return
        c1, c2 = st.columns(2)
        with c1:
            interval = st.number_input(
                "Reading interval [min]", 1.0, 120.0, 10.0, 1.0,
                key="hm_cf_int", help="How often the camera reads the "
                                      "produced volume.")
        with c2:
            noise = st.number_input(
                "Reading error σ [ml]", 0.0, 1.0, 0.02, 0.01,
                key="hm_cf_noise", format="%.3f",
                help="Standard deviation of the Gaussian error added to "
                     "each reading. Typical tube readings: 0.01–0.05 ml.")
        t_h, prod = synthetic_measurements(res, interval, noise, seed=0)
        sigma = noise if noise > 0 else None
        truth_cf = cf_inputs
    else:
        up = st.file_uploader(
            "Production record (.csv)", type=["csv"], key="hm_cf_up",
            help="Columns time_h and produced_ml (cumulative). The file "
                 "from 'Download production record' has this layout. The "
                 "speed schedule above must match the experiment.")
        sig_in = st.number_input(
            "Reading error σ [ml] (0 = estimate from the fit)", 0.0, 1.0,
            0.0, 0.01, key="hm_cf_sig", format="%.3f")
        if up is None:
            return
        try:
            df = pd.read_csv(up)
            t_h = df["time_h"].to_numpy(float)
            prod = df["produced_ml"].to_numpy(float)
        except Exception as e:
            st.error(f"Could not read the file: {e}. It needs columns "
                     f"time_h and produced_ml.")
            return
        keep = np.isfinite(t_h) & np.isfinite(prod)
        t_h, prod = t_h[keep], prod[keep]
        sigma = sig_in if sig_in > 0 else None
        if t_h.size<2 or t_h.min()<0 or np.any(np.diff(t_h)<=0):
            st.error("Supply two or more valid rows with increasing, non-negative times.")
            return
        if t_h.max() > sum(s["hours"] for s in schedule) + 1e-6:
            st.markdown('<div class="warn-box">The data run longer than '
                        'the speed schedule above. Extend the schedule '
                        'to match the experiment.</div>',
                        unsafe_allow_html=True)
            return
    st.caption(f"{t_h.size} readings.")

    # -- What to fit --------------------------------------------------------
    st.markdown("**Parameters to fit**")
    table = parameter_table(cf_inputs)
    cols = st.columns(3)
    free = []
    for i, p in enumerate(table):
        with cols[i % 3]:
            if st.checkbox(_param_label(p["key"]), value=p["default_free"],
                           key=f"hm_cf_free_{p['key'][0]}_{p['key'][1]}"):
                free.append(p["key"])
    c1, c2 = st.columns(2)
    with c1:
        eq_start = st.checkbox(
            f"Start Pc and {frame['end']} from the end-of-step volumes",
            value=True,
            key="hm_cf_eqstart",
            help="The equilibrium fit of the previous tab, used as the "
                 "first guess, as in the published workflow.")
    with c2:
        offset = st.number_input(
            "Move the starting kr values from the Two-Phase values by [%]",
            0.0, 80.0, 25.0 if truth_cf is not None else 0.0, 5.0,
            key="hm_cf_offset",
            help="For synthetic data the Two-Phase values are the truth, "
                 "so the fit should not start there.")
    if not free:
        st.caption("Tick at least one parameter.")
        return

    key = json.dumps([fingerprint, t_h.tolist(), prod.tolist(), sigma,
                      [list(k) for k in free], eq_start, offset],
                     default=str)
    stored = st.session_state.get("hm_cf_result")
    out = stored[1] if stored and stored[0] == key else None

    if st.button("Run history matching", type="primary",
                 key="hm_cf_run"):
        start = copy.deepcopy(cf_inputs)
        by_key = {p["key"]: p for p in table}
        for k in free:
            if k[0] == "kr" and offset > 0:
                lo, hi = by_key[k]["bounds"]
                v = get_value(start, k) * (1.0 + offset / 100.0)
                if v > hi:
                    v = get_value(start, k) * (1.0 - offset / 100.0)
                set_value(start, k, float(np.clip(v, lo, hi)))
        if eq_start and any(k[0] in ("pc", "swr") for k in free):
            with st.spinner("First guess from the end-of-step volumes…"):
                eq = equilibrium_start(start, schedule, t_h, prod, PV_ml,
                                       fit_swr=SWR_KEY in free)
            if eq.get("params"):
                if any(k[0] == "pc" for k in free):
                    start["pc"]["params"] = dict(eq["params"])
                if SWR_KEY in free:
                    start["S_disp_r"] = eq["S_wr"]
        status = st.empty()

        def on_call(n, sse, best):
            if n % 5 == 0 or n == 1:
                status.caption(f"Simulation {n} · best objective "
                               f"{best:.4g}")

        with st.spinner("History matching…"):
            try:
                fit = fit_production(start, t_h, prod, free,
                                     sigma_ml=sigma, on_call=on_call)
                start_res = run_centrifuge(start)
            except RuntimeError as e:
                status.empty()
                st.error(f"{e} Try another start (turn off the start from "
                         f"the end-of-step volumes, or change the Pc "
                         f"inputs).")
                return
        status.empty()
        out = {"fit": fit, "start": start, "start_res": start_res}
        st.session_state["hm_cf_result"] = (key, out)
    if out is None:
        return

    fit, start = out["fit"], out["start"]
    sig_txt = (f"reading error σ = {sigma:g} ml" if sigma
               else "σ estimated from the misfit")
    st.markdown(
        f'<div class="metric-card"><b>RMS misfit:</b> <code>'
        f'{fit["rmse_ml"]:.4f}</code> ml ({sig_txt}) · <b>χ²<sub>red</sub>'
        f'</b> <code>{fit["chi2_red"]:.3f}</code> · {fit["n_calls"]} '
        f'simulations in {fit["wall_s"]:.1f} s<br><span style="color:'
        f'#6B7785">{fit["message"]}</span></div>',
        unsafe_allow_html=True)

    rows = []
    for k in fit["free_keys"]:
        row = {"Parameter": _param_label(k),
               "Start": get_value(start, k),
               "Fitted": fit["params"][k],
               "± 1σ": fit["std"][k]}
        if truth_cf is not None:
            tv = get_value(truth_cf, k)
            row["Truth"] = tv
            row["Truth within 2σ?"] = (
                "yes" if abs(fit["params"][k] - tv) <= 2 * fit["std"][k]
                else "no")
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), hide_index=True,
                 column_config={c: st.column_config.NumberColumn(
                     format="%.4g") for c in ("Start", "Fitted", "± 1σ",
                                              "Truth")})
    if len(fit["free_keys"]) > 1:
        labels = [_param_label(k) for k in fit["free_keys"]]
        st.caption("Correlation between the fitted parameters (near ±1: "
                   "the data cannot separate them).")
        st.dataframe(pd.DataFrame(np.round(fit["corr"], 2), index=labels,
                                  columns=labels))
    st.caption("± 1σ comes from the curvature of the misfit at the best "
               "fit (linearised), the standard least-squares estimate. "
               "It understates the spread when parameters trade off "
               "along a curved ridge.")

    show_chart(build_production_chart(
        fit["res"], measured=(t_h, prod), start_res=out["start_res"],
        sim_name="history match"), height=460)

    pc_curves = []
    if truth_cf is not None:
        sw, pc = pc_curve(truth_cf)
        pc_curves.append({"x": sw, "y": pc, "name": "truth",
                          "color": "#E04848", "dash": "dash"})
    sw, pc = pc_curve(start)
    pc_curves.append({"x": sw, "y": pc, "name": "start",
                      "color": "#53697C", "dash": "dot", "width": 1.6})
    sw, pc = pc_curve(fit["cf"])
    pc_curves.append({"x": sw, "y": pc, "name": "history match",
                      "color": "#006FBE", "dash": "solid"})
    show_chart(build_curve_chart(pc_curves, "Wetting saturation S_w  [-]",
                                 "Capillary pressure Pc  [mbar]",
                                 "Capillary pressure",
                                 y_log=not frame["imb"],
                                 y_range=(imbibition_pc_range(fit["res"])
                                          if frame["imb"] else None)),
               height=520)

    kr_curves = []
    if truth_cf is not None:
        kr_curves += _kr_curves(truth_cf, "truth", "#E04848", "dash")
    kr_curves += _kr_curves(start, "start", "#53697C", "dot")
    kr_curves += _kr_curves(fit["cf"], "history match", "#006FBE", "solid")
    show_chart(build_curve_chart(kr_curves, "Wetting saturation S_w  [-]",
                                 "Relative permeability kr  [-]",
                                 "Relative permeability",
                                 y_range=(0.0, 1.02)), height=520)


with tab_sim:
    run = st.button("Run centrifuge simulation", type="primary",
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

with tab_hm:
    show_history_match(res)