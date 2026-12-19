"""
CoreFlood Lab — Joint Fit (Phase 4, Step 4.4).

Fits one set of saturation functions (kr of both phases, Pc, S_wr) to a
core flood and a centrifuge experiment at the same time, and compares
the result with fitting each experiment alone. Data come from the
Comparison page (core flood) and the Centrifuge page (centrifuge) of
this session. The fitting code is utils/joint_fit.py.
"""

import copy
import json

import numpy as np
import pandas as pd
import streamlit as st

from utils.ui import inject_shared_css, render_header
from utils.plotting import show_chart
from utils.centrifuge_solver import run_centrifuge
from utils.centrifuge_fit import (
    parameter_table, get_value, synthetic_measurements, equilibrium_start,
    SWR_KEY,
)
from utils.centrifuge_pc import pc_curve, experiment_frame, \
    wetting_saturation
from utils.centrifuge_plots import build_production_chart, \
    build_curve_chart, imbibition_pc_range
from utils.joint_fit import MODES, default_free, fit_experiments
from utils.joint_plots import build_uncertainty_chart, build_dp_chart
from utils.kr_models import get_model_class
from utils.pc_models import get_pc_model_class
from utils.twophase import make_kr_functions
from utils.twophase_solver import run_forward

from utils.maintenance import maintenance_gate
maintenance_gate()

from utils.studio import parameter_label, validate_record
render_header("CoreFlood Lab — Joint Fit")

st.markdown(
    '<div class="info-box">One set of kr curves, Pc curve and S<sub>wr'
    '</sub> must reproduce <b>both</b> experiments: the pressure drop of '
    'the core flood and the produced volume of the centrifuge. Each '
    'experiment may constrain different parameters. The core flood mainly '
    'sees the injected phase and how the two kr curves combine; the '
    'centrifuge sees the displaced-phase kr, the Pc curve and S<sub>wr'
    '</sub>. The page fits each experiment alone and both together on '
    'the same data, so the gain is visible.</div>',
    unsafe_allow_html=True,
)

# -- 1. Data -------------------------------------------------------------------
st.markdown('<div class="section-label">1 · DATA</div>',
            unsafe_allow_html=True)
cmp_data = st.session_state.get("cmp_data")
cmp_inp = st.session_state.get("cmp_inp")
cf_saved = st.session_state.get("cf_result")
missing = []
if cmp_data is None or cmp_inp is None:
    missing.append("a core flood: run the <b>Comparison</b> page (it "
                   "generates synthetic data or takes your upload)")
if cf_saved is None:
    missing.append("a centrifuge run: press <b>Run centrifuge "
                   "simulation</b> on the <b>Centrifuge</b> page")
if missing:
    st.markdown('<div class="warn-box">This page needs, in this session, '
                + " and ".join(missing) + '.</div>',
                unsafe_allow_html=True)
    st.stop()

cf_inputs = json.loads(cf_saved[0])
cf_res = cf_saved[1]
if cf_inputs["kr"]["model"] != cmp_inp["kr"]["model"]:
    st.markdown(
        f'<div class="warn-box">The core flood used the '
        f'{cmp_inp["kr"]["model"]} kr model and the centrifuge the '
        f'{cf_inputs["kr"]["model"]} model. Use one model on both pages.'
        f'</div>', unsafe_allow_html=True)
    st.stop()

_pf = cmp_inp.get("process_type", "drainage")
_pc = cf_inputs.get("process_type", "drainage")
if _pf != _pc:
    st.markdown(
        f'<div class="warn-box">The core flood is {_pf} and the centrifuge '
        f'run is {_pc}. Drainage and imbibition have different kr and Pc '
        f'curves (hysteresis), so they cannot share one set. Run both as '
        f'the same process.</div>', unsafe_allow_html=True)
    st.stop()

if cmp_inp["pc"]["enabled"] and cmp_inp["pc"]["model"]!=cf_inputs["pc"]["model"]:
    st.error("Capillary pressure models differ. Select compatible models before fitting a shared Pc curve.")
    st.stop()
if not cmp_inp["pc"]["enabled"]:
    st.caption("Pc is off for the flood. Only the rotor record constrains the Pc parameters.")
c1, c2 = st.columns(2)
with c1:
    st.markdown("**Core flood** (from the Comparison page)")
    t_cfd = np.asarray(cmp_data["t_min"], float)
    dp_cfd = np.asarray(cmp_data["dp_measured"], float)
    sig_known = cmp_data.get("sigma_mbar")
    sig_dp = st.number_input(
        "Pressure reading error σ [mbar]", 1e-4, 1e4,
        float(sig_known) if sig_known else 1.0, 0.1, key="jf_sig_dp",
        format="%.4g",
        help="Known for synthetic data. For measured data, use your "
             "gauge's error or the RMS misfit of the best Comparison "
             "fit.")
    st.caption(f"{t_cfd.size} pressure readings over {t_cfd.max():.1f} "
               f"min · {cmp_inp['injected']['name']} displacing "
               f"{cmp_inp['displaced']['name']}.")
with c2:
    st.markdown("**Centrifuge** (from the Centrifuge page)")
    from utils.studio import rotor_series
    rotor_source=st.radio("Centrifuge data",["Simulated sample","Production CSV"],horizontal=True,key="jf_source")
    synthetic=rotor_source=="Simulated sample"
    sig_v=st.number_input("Reading error σ [mL]",1e-4,1.0,0.02,0.01,key="jf_sig_v",format="%.4g")
    interval=None
    if synthetic:
        interval=st.number_input("Reading interval [min]",1.0,120.0,10.0,1.0,key="jf_int")
        t_cf,v_cf=synthetic_measurements(cf_res,interval,sig_v,seed=0)
        st.caption(f"{t_cf.size} simulated readings · Gaussian noise · seed 0")
    else:
        up=st.file_uploader("Cumulative production · time_h, produced_ml",type=["csv"],key="jf_csv")
        if up is None:
            st.stop()
        try:
            t_cf,v_cf=rotor_series(pd.read_csv(up),cf_inputs["schedule"])
        except (ValueError,TypeError,KeyError,pd.errors.ParserError) as error:
            st.error(f"Check time_h and produced_ml. {error}")
            st.stop()
        st.caption(f"{len(t_cf)} uploaded readings · {t_cf[-1]:.3g} h")
        if not st.checkbox("I checked the rotor schedule, units and shared rock and fluid assumptions.",key="jf_confirm"):
            st.stop()
if any(cf_inputs[role]["name"]!=cmp_inp[role]["name"] for role in ["injected","displaced"]):
    st.error("Fluid names or roles differ. Reconcile the experiments before sharing curves.")
    st.stop()
truth_known = synthetic and cmp_data.get("truth_params") is not None
st.info("Core flood · "+("simulated" if cmp_data.get("truth_params") is not None else "uploaded")+
    "   /   Centrifuge · "+("simulated" if synthetic else "uploaded")+
    ". Shared curves require compatible rock and wettability. Check both records independently.")
truth_cf = cf_inputs if truth_known else None

# -- 2. Fits -------------------------------------------------------------------
st.markdown('<div class="section-label">2 · FITS</div>',
            unsafe_allow_html=True)
modes = st.multiselect("Fits to run", list(MODES), default=list(MODES),
                       key="jf_modes",
                       help="Each fit uses the parameters it can resolve: "
                            "core flood alone fits the kr curves; "
                            "centrifuge alone the displaced-phase kr, Pc "
                            "and S_wr; the joint fit all of them.")
offset = st.number_input(
    "Move the starting kr values from the Two-Phase values by [%]", 0.0,
    80.0, 25.0 if truth_known else 0.0, 5.0, key="jf_offset",
    help="For synthetic data the Two-Phase values are the truth, so the "
         "fits should not start there. Pc and S_wr start from the "
         "centrifuge's end-of-step volumes.")
st.caption("Run time: about 15 s for the core flood alone, 15 s for the "
           "centrifuge alone and 45 s for the joint fit.")


def label(key):
    g, n = key
    if g == "swr":
        return experiment_frame(cf_inputs)["end"]
    if g == "pc":
        cfg = get_pc_model_class(cf_inputs["pc"]["model"]).param_display
        return "Pc · " + cfg.get(n, {}).get("label", n)
    kcls = get_model_class(cf_inputs["kr"]["model"])
    lab = kcls.param_display.get(n, {}).get("label", n)
    phase = (cf_inputs["displaced"]["name"]
             if n in getattr(kcls, "displaced_param_names", [])
             else cf_inputs["injected"]["name"])
    return f"kr {phase} · {lab}"


key = json.dumps([cf_saved[0], cmp_inp, t_cfd.tolist(), dp_cfd.tolist(),
                  sig_dp, interval, sig_v, modes, offset, rotor_source, t_cf.tolist(), v_cf.tolist()], default=str)
stored = st.session_state.get("jf_result")
out = stored[1] if stored and stored[0] == key else None

if st.button("Run joint history matching", type="primary",
             key="jf_run", disabled=not modes):
    start_cf, start_cfd = copy.deepcopy(cf_inputs), copy.deepcopy(cmp_inp)
    by_key = {p["key"]: p for p in parameter_table(cf_inputs)}
    for k, p in by_key.items():
        if p["group"] != "kr" or offset <= 0:
            continue
        lo, hi = p["bounds"]
        v = get_value(cf_inputs, k) * (1.0 + offset / 100.0)
        if v > hi:
            v = get_value(cf_inputs, k) * (1.0 - offset / 100.0)
        v = float(np.clip(v, lo, hi))
        start_cf["kr"]["params"][k[1]] = v
        start_cfd["kr"]["params"][k[1]] = v
    with st.spinner("First guess for Pc and S_wr…"):
        try:
            eq = equilibrium_start(start_cf, cf_inputs["schedule"], t_cf, v_cf, cf_res["PV_ml"])
        except (ValueError,RuntimeError,ArithmeticError) as error:
            st.error(f"Cannot initialize Pc from step endpoints. Check the schedule and production. {error}")
            st.stop()
    if eq.get("params"):
        start_cf["pc"]["params"] = dict(eq["params"])
        start_cf["S_disp_r"] = eq["S_wr"]
        start_cfd["S_disp_r"] = eq["S_wr"]
    fits = {}
    status = st.empty()
    for mode in modes:
        free = default_free(mode, cf_inputs, cmp_inp)

        def on_call(n, sse, best, mode=mode):
            if n % 5 == 0 or n == 1:
                status.caption(f"{mode}: simulation {n} · best objective "
                               f"{best:.4g}")

        with st.spinner(f"Fitting: {mode}…"):
            fits[mode] = fit_experiments(
                start_cf, start_cfd, free,
                cf_data=(t_cf, v_cf, sig_v) if mode != "Core flood only"
                else None,
                cfd_data=(t_cfd, dp_cfd, sig_dp)
                if mode != "Centrifuge only" else None,
                on_call=on_call)
    status.empty()
    out = {"fits": fits, "start_cf": start_cf}
    st.session_state["jf_result"] = (key, out)

if out is None:
    st.stop()

# -- Results -------------------------------------------------------------------
st.markdown('<div class="section-label">RESULTS</div>',
            unsafe_allow_html=True)
fits = out["fits"]
for mode,answer in fits.items():
    st.caption(mode+" · "+answer["message"])
all_keys = [p["key"] for p in parameter_table(cf_inputs)]
bounds = {p["key"]: p["bounds"] for p in parameter_table(cf_inputs)}


def cell(f, k):
    if k not in f["params"]:
        return "fixed"
    v = f["params"][k]
    lo, hi = bounds[k]
    if min(v - lo, hi - v) < 0.005 * (hi - lo):
        return f"{v:.4g} (at bound)"
    return f"{v:.4g} ± {f['std'][k]:.2g}"


rows = []
for k in all_keys:
    row = {"Parameter": label(k)}
    for mode, f in fits.items():
        row[mode] = cell(f, k)
    if truth_known:
        row["Truth"] = f"{get_value(truth_cf, k):.4g}"
    rows.append(row)
summary = {"Parameter": "χ²_red · simulations · time"}
for mode, f in fits.items():
    summary[mode] = (f"{f['chi2_red']:.3f} · {f['n_calls']} · "
                     f"{f['wall_s']:.0f} s")
if truth_known:
    summary["Truth"] = ""
rows.append(summary)
st.dataframe(pd.DataFrame(rows), hide_index=True)
st.caption("Fitted value ± 1σ (linearised, at the best fit). 'fixed': "
           "the fit cannot resolve that parameter and holds it at its "
           "starting value. 'at bound': the value sits on its allowed "
           "limit, where the linearised σ means nothing. χ²_red near 1 "
           "means the misfit equals the reading errors.")

show_chart(build_uncertainty_chart(fits, all_keys,
                                   [label(k) for k in all_keys], bounds),
           height=470)

best_mode = "Joint" if "Joint" in fits else list(fits)[-1]
f = fits[best_mode]
st.markdown(f'<div class="section-label">{best_mode.upper()} FIT</div>',
            unsafe_allow_html=True)
if f.get("rms_cfd_mbar") is not None:
    r = run_forward(f["cfd"])
    show_chart(build_dp_chart(t_cfd, dp_cfd, r["t_dense_min"],
                              r["dP_dense_mbar"],
                              label=f"{best_mode.lower()} fit"), height=420)
if f.get("rms_cf_ml") is not None:
    show_chart(build_production_chart(
        run_centrifuge(f["cf"]), measured=(t_cf, v_cf),
        sim_name=f"{best_mode.lower()} fit"), height=440)


def kr_lines(cf, name, color, dash):
    kr_n, kr_w = make_kr_functions(cf)
    s = np.linspace(cf["S_inj_r"], 1.0 - cf["S_disp_r"], 300)
    sw = wetting_saturation(cf, s)
    return [{"x": sw, "y": kr_w(s), "name": f"kr {cf['displaced']['name']}, {name}",
             "color": color, "dash": dash},
            {"x": sw, "y": kr_n(s), "name": f"kr {cf['injected']['name']}, {name}",
             "color": color, "dash": dash, "width": 1.4}]


curves = []
if truth_known:
    curves += kr_lines(truth_cf, "truth", "#E04848", "dash")
curves += kr_lines(f["cf"], best_mode.lower(), "#006FBE", "solid")
show_chart(build_curve_chart(curves, "Wetting saturation S_w  [-]",
                             "Relative permeability kr  [-]",
                             "Relative permeability", y_range=(0.0, 1.02)),
           height=520)
if any(k[0] == "pc" for k in f["params"]):
    pcs = []
    if truth_known:
        sw, pc = pc_curve(truth_cf)
        pcs.append({"x": sw, "y": pc, "name": "truth", "color": "#E04848",
                    "dash": "dash"})
    sw, pc = pc_curve(f["cf"])
    pcs.append({"x": sw, "y": pc, "name": best_mode.lower(),
                "color": "#006FBE", "dash": "solid"})
    show_chart(build_curve_chart(pcs, "Wetting saturation S_w  [-]",
                                 "Capillary pressure Pc  [mbar]",
                                 "Capillary pressure",
                                 y_log=not experiment_frame(cf_inputs)["imb"],
                                 y_range=(imbibition_pc_range(cf_res)
                                          if experiment_frame(cf_inputs)["imb"]
                                          else None)),
               height=520)