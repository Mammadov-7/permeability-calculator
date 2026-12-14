"""
CoreFlood Lab — Forward Uncertainty (Step 3.2).

Takes a RANGE of plausible kr parameters and runs the forward simulator
once per sample, so you can see how much the predictions move.

Step 3.1 showed the fitted parameters are uncertain. This page answers
the follow-up: so what? If kr_inj_max could be 0.47 or 0.72, how
different are the pressure history, the breakthrough time and the
recovery factor?

Inputs come from the Two-Phase page, with a default case as a fallback
so a cold link works. Priors can be filled automatically from a
Comparison run in the same session — the spread the optimizers produced
is the uncertainty the data leaves behind, which is a far more
defensible width than a flat percentage.
"""

import copy
import math
import time

import numpy as np
import streamlit as st

from utils.ui import inject_shared_css, render_header
from utils.kr_models import get_model_class, KR_MODEL_CHOICES
from utils.pc_models import pc_models_for_process
from utils.phases import get_all_phases
from utils.plotting import render_chart_html, show_chart
from utils.uncertainty import (
    prepare_inputs, default_priors, priors_from_runs, screen_runs_by_fit,
    sample_priors, run_monte_carlo, percentile_band, summary_table,
    samples_table, max_recovery_factor, _recovery_factor,
    FIT_SCREEN_LEVEL,
)
from utils.uncertainty_plots import (
    build_dp_envelope, build_profile_envelope, build_histogram,
)
from utils.posterior import diagnose, posterior_draws

st.set_page_config(
    page_title="CoreFlood Lab — Forward Uncertainty",
    page_icon="🛢️",
    layout="wide",
    initial_sidebar_state="expanded",
)
from utils.maintenance import maintenance_gate
maintenance_gate()

inject_shared_css()
render_header("CoreFlood Lab — Forward Uncertainty")


# -- Default inputs so a cold link works ------------------------------------
def _default_phase(all_phases, name):
    b = all_phases[name]
    return {
        "name": name,
        "type": b["type"],
        "density_kg_m3": b["density_kg_m3"],
        "viscosity_cP": b["viscosity_cP"],
        "eos_model": b.get("eos_model", "incompressible"),
        "compressibility_1_per_Pa": b.get("compressibility_1_per_Pa"),
        "molar_mass_g_mol": b.get("molar_mass_g_mol"),
        "Tc_K": b.get("Tc_K"),
        "Pc_Pa": b.get("Pc_Pa"),
        "omega": b.get("omega"),
    }


def _default_inputs():
    all_phases = get_all_phases()
    model_name = KR_MODEL_CHOICES[0]
    mc = get_model_class(model_name)
    D_cm = 3.8
    return {
        "process_type": "drainage",
        "injected":  _default_phase(all_phases, "H2"),
        "displaced": _default_phase(all_phases, "Brine (3% NaCl)"),
        "S_inj_r": 0.0,
        "S_disp_r": 0.20,
        "kr": {"model": model_name, "params": dict(mc.defaults)},
        "pc": {"enabled": False,
               "model": pc_models_for_process("drainage")[0],
               "params": {}},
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
        'session found. Open the <b>Two-Phase</b> page in this session '
        'to set your own core, phases, kr model and parameters.</div>',
        unsafe_allow_html=True,
    )

model_cls = get_model_class(tp_inputs["kr"]["model"])
param_names = list(model_cls.parameter_names)
base_params = dict(tp_inputs["kr"]["params"])

st.markdown(
    '<div class="info-box">Each selected parameter is given a range '
    'rather than a single value. The simulator runs once per sample, '
    'and the spread of the results shows how much the uncertainty in '
    'kr costs you in the quantities you would actually predict.</div>',
    unsafe_allow_html=True,
)

st.markdown(
    f'<div class="metric-card">'
    f'<b>Model:</b> <code>{tp_inputs["kr"]["model"]}</code> · '
    f'<b>Process:</b> <code>{tp_inputs["process_type"]}</code> · '
    f'<b>Injected:</b> {tp_inputs["injected"]["name"]} · '
    f'<b>Displaced:</b> {tp_inputs["displaced"]["name"]}<br>'
    f'<b>Base kr parameters:</b> '
    + ", ".join(f"<b>{n}</b>=<code>{base_params[n]:.4g}</code>"
                for n in param_names)
    + '</div>',
    unsafe_allow_html=True,
)

# -- Which parameters are uncertain -----------------------------------------
st.markdown('<div class="section-label">▌ UNCERTAIN PARAMETERS</div>',
            unsafe_allow_html=True)
st.caption("Unchecked parameters are held at their base value in every "
           "sample.")

for _n in param_names:
    st.session_state.setdefault(f"unc_vary_{_n}", True)

cols = st.columns(min(4, len(param_names)))
vary_mask = []
for i, name in enumerate(param_names):
    with cols[i % len(cols)]:
        vary_mask.append(st.checkbox(f"Vary {name}",
                                     key=f"unc_vary_{name}"))

free_names = [n for n, m in zip(param_names, vary_mask) if m]

# -- Priors -----------------------------------------------------------------
st.markdown('<div class="section-label">▌ PRIORS</div>',
            unsafe_allow_html=True)

cmp_runs = st.session_state.get("cmp_runs")
cmp_mask = st.session_state.get("cmp_mask")


def _runs_signature(runs):
    """Identifies a Comparison result, so a stale screen report can be
    recognised after a new Comparison run."""
    # str() so a failed run's NaN SSE still compares equal to itself.
    return tuple((r.get("label"), str(r.get("sse"))) for r in (runs or []))

c_fill, c_note = st.columns([1, 3])
with c_fill:
    fill_clicked = st.button(
        "Fill from Comparison run",
        disabled=not (cmp_runs and cmp_mask),
        key="unc_fill",
    )
with c_note:
    if cmp_runs and cmp_mask:
        st.caption("Sets each prior to the range the optimizers landed "
                   "in on the last Comparison run, widened by 10% at "
                   "each end. Only runs whose fit is statistically as "
                   "good as the best one count (Δχ² screen).")
    else:
        st.caption("No Comparison run in this session. Run the "
                   "Comparison page first to derive priors from it, or "
                   "set the ranges by hand below.")

if fill_clicked:
    n_free_cmp = sum(1 for m in cmp_mask if m)
    screen = screen_runs_by_fit(cmp_runs, n_free_cmp)
    derived = priors_from_runs(cmp_runs, model_cls, cmp_mask)
    if derived:
        for name, p in derived.items():
            st.session_state[f"unc_kind_{name}"] = "uniform"
            st.session_state[f"unc_lo_{name}"] = float(p["lo"])
            st.session_state[f"unc_hi_{name}"] = float(p["hi"])
        st.session_state["unc_screen"] = {
            "rows": screen["rows"], "threshold": screen["threshold"],
            "sigma_mbar": screen["sigma_mbar"],
            "sigma_source": screen["sigma_source"], "note": screen["note"],
            "n_kept": len(screen["kept"]),
            "n_rejected": len(screen["rejected"]),
            "n_free": n_free_cmp, "signature": _runs_signature(cmp_runs),
        }
    else:
        st.session_state.pop("unc_screen", None)
        st.warning("That Comparison run has no usable fits.")

# Report of which runs set the priors. Kept in session state so it stays
# visible after the page reruns, not only on the click — but hidden once
# a newer Comparison run has replaced the one it describes.
_screen = st.session_state.get("unc_screen")
if _screen and _screen["signature"] != _runs_signature(cmp_runs):
    _screen = None
if _screen:
    _n_kept, _n_all = _screen["n_kept"], len(_screen["rows"])
    st.success(f"Priors set from {_n_kept} of {_n_all} Comparison runs.")
    with st.expander("Which runs set the priors (Δχ² screen)",
                     expanded=_screen["n_rejected"] > 0):
        st.dataframe(
            [{"Optimizer": r["optimizer"],
              "χ²_red": (f"{r['chi2_red']:.3f}"
                         if np.isfinite(r["chi2_red"]) else "—"),
              "Δχ² vs best": (f"{r['delta_chi2']:.2f}"
                              if np.isfinite(r["delta_chi2"]) else "—"),
              "Used": "yes" if r["kept"] else "no — fit significantly "
                                                "worse"}
             for r in _screen["rows"]],
            hide_index=True,
        )
        if _screen["note"]:
            st.caption(_screen["note"])
        else:
            _src = ("known from the synthetic data"
                    if _screen["sigma_source"] == "known"
                    else "estimated from the best fit")
            st.caption(
                f"A run is used when its total χ² is within "
                f"{_screen['threshold']:.2f} of the best run's — the "
                f"{FIT_SCREEN_LEVEL:.0%} joint confidence limit for "
                f"{_screen['n_free']} free parameters. Noise level "
                f"σ = {_screen['sigma_mbar']:.3f} mbar, {_src}."
            )
        if _n_kept == 1:
            st.caption(
                "Only one run passed, so each prior is a ±5% band around "
                "it. That reflects how few fits were available, not how "
                "well the data determines the parameters — the full "
                "uncertainty needs posterior sampling (MCMC, Step 3.3)."
            )

seed_priors = default_priors(model_cls, base_params, vary_mask)
priors = {}

for name in free_names:
    d = seed_priors.get(name, {"kind": "uniform",
                               "lo": base_params[name] * 0.8,
                               "hi": base_params[name] * 1.2})
    st.session_state.setdefault(f"unc_kind_{name}", d["kind"])
    st.session_state.setdefault(f"unc_lo_{name}", float(d["lo"]))
    st.session_state.setdefault(f"unc_hi_{name}", float(d["hi"]))
    st.session_state.setdefault(f"unc_mean_{name}",
                                float(base_params[name]))
    st.session_state.setdefault(
        f"unc_sd_{name}", float(max(abs(base_params[name]) * 0.1, 1e-6)))

    lo_b, hi_b = model_cls.parameter_bounds[name]
    c0, c1, c2, c3 = st.columns([1.2, 1.0, 1.2, 1.2])
    with c0:
        st.markdown(f'<div class="row-label">{name} '
                    f'<span style="color:#6B7785">'
                    f'(base {base_params[name]:.4g})</span></div>',
                    unsafe_allow_html=True)
    with c1:
        kind = st.selectbox("kind", ["uniform", "gaussian"],
                            key=f"unc_kind_{name}",
                            label_visibility="collapsed")
    if kind == "uniform":
        with c2:
            lo = st.number_input("lo", key=f"unc_lo_{name}",
                                 format="%g",
                                 label_visibility="collapsed")
        with c3:
            hi = st.number_input("hi", key=f"unc_hi_{name}",
                                 format="%g",
                                 label_visibility="collapsed")
        priors[name] = {"kind": "uniform",
                        "lo": min(lo, hi), "hi": max(lo, hi)}
    else:
        with c2:
            mean = st.number_input("mean", key=f"unc_mean_{name}",
                                   format="%g",
                                   label_visibility="collapsed")
        with c3:
            sd = st.number_input("sd", key=f"unc_sd_{name}",
                                 min_value=0.0, format="%g",
                                 label_visibility="collapsed")
        priors[name] = {"kind": "gaussian",
                        "mean": mean, "sd": max(sd, 1e-9)}

    out_of_bounds = (
        (kind == "uniform" and (priors[name]["lo"] < lo_b
                                or priors[name]["hi"] > hi_b))
    )
    if out_of_bounds:
        st.caption(f"Range reaches outside the model bounds "
                   f"[{lo_b:g}, {hi_b:g}] — samples are clipped.")

# -- Settings ---------------------------------------------------------------
st.markdown('<div class="section-label">▌ SETTINGS</div>',
            unsafe_allow_html=True)

s1, s2, s3 = st.columns(3)
with s1:
    n_samples = st.number_input(
        "Samples", 20, 1000, 200, 20, key="unc_nsamples",
        help="Latin hypercube draws. 200 covers the ranges well and "
             "costs about half a minute at N = 40 with Pc off.",
    )
with s2:
    n_cells = st.number_input(
        "Grid cells N (override)", 20, 200,
        min(40, int(tp_inputs["numerical"]["N_cells"])), 10,
        key="unc_ncells",
    )
with s3:
    seed = st.number_input("Random seed", 0, 9999, 0, 1, key="unc_seed")

force_pc_off = st.checkbox(
    "Force capillary pressure off", value=True, key="unc_pc_off",
    help="Recommended. Pc multiplies the cost of every forward call by "
         "roughly ten, and the uncertainty being propagated is in kr.",
)

# -- Optional: draw samples from the Step 3.3 posterior ----------------------
# The ranges above treat each parameter independently. The posterior keeps
# the trade-offs between parameters (e.g. kr_inj_max against n_disp), so
# predictions drawn from it carry the uncertainty the data really leaves.
post_res = st.session_state.get("post_result")
use_posterior = False
if post_res:
    post_prob = post_res["problem"]
    if post_prob.model_name != tp_inputs["kr"]["model"]:
        st.caption(f"A posterior exists for the {post_prob.model_name} "
                   f"model, but this page uses "
                   f"{tp_inputs['kr']['model']} — it cannot be used here.")
    else:
        post_diag = diagnose(post_res["arrays"])
        use_posterior = st.checkbox(
            "Draw samples from the posterior (Step 3.3) instead of the "
            "ranges above",
            key="unc_use_post",
            help="Each Monte Carlo sample is one parameter set from the "
                 "posterior, so parameters that trade off against each "
                 "other move together. Parameters the posterior did not "
                 "sample stay at their base value.")
        if use_posterior and not post_diag["converged"]:
            st.caption("That posterior chain is not converged (preview "
                       "only), so the predictions are indicative.")

ready = len(free_names) > 0 or use_posterior
if not ready:
    st.markdown('<div class="error-box">⛔ Select at least one parameter '
                'to vary.</div>', unsafe_allow_html=True)

run_clicked = st.button("▶  Run Monte Carlo", type="primary",
                        disabled=not ready, key="unc_run")

# -- Execute ----------------------------------------------------------------
if run_clicked:
    inp = prepare_inputs(tp_inputs, force_pc_off=force_pc_off,
                         n_cells=int(n_cells))
    status = st.empty()
    bar = st.progress(0.0)

    detail = st.empty()

    if use_posterior:
        samples = posterior_draws(post_res, int(n_samples), seed=int(seed))
        priors = {"source": "posterior (Step 3.3)"}
    else:
        samples = sample_priors(priors, model_cls, int(n_samples),
                                seed=int(seed))

    # One run at the base parameters, for a reference line on each
    # histogram: the single-point prediction the bands are spread around.
    status.info("Running the base case…")
    base_mc = None
    try:
        from utils.twophase_solver import run_forward
        base_res = run_forward(inp)
        base_mc = {
            "bt_time": (np.nan if base_res["BT_time_min"] is None
                        else float(base_res["BT_time_min"])),
            "rf": _recovery_factor(
                np.asarray(base_res["S_inj_profiles"])[-1],
                inp["S_inj_r"]) * 100.0,
            "final_dp": float(np.asarray(base_res["dP_mbar"])[-1]),
        }
    except Exception as e:
        st.warning(f"Base-case run failed ({e}) — reference lines "
                   f"will be omitted.")

    _t0 = time.perf_counter()

    def _on_sample(i, n):
        # Throttled to ~40 updates so a long run does not flood the
        # browser connection (same rule as the Comparison page).
        if not (i == 1 or i % max(1, n // 40) == 0 or i == n):
            return
        try:
            bar.progress(min(i / n, 1.0))
            status.info(f"Sample {i}/{n}")
            elapsed = time.perf_counter() - _t0
            left = elapsed / i * (n - i)
            em, es = divmod(int(elapsed), 60)
            lm, ls = divmod(int(left), 60)
            detail.markdown(
                f'<div class="metric-card">'
                f'forward run <code>{i}</code> of <code>{n}</code> · '
                f'elapsed <code>{em}m {es:02d}s</code> · '
                f'about <code>{lm}m {ls:02d}s</code> left<br>'
                f'<span style="color:#6B7785">If the count stops '
                f'climbing, the run has stalled.</span></div>',
                unsafe_allow_html=True,
            )
        except Exception:
            pass    # a display hiccup must never abort the run

    try:
        with st.spinner(f"Running {len(samples)} forward simulations…"):
            mc = run_monte_carlo(inp, samples, on_sample=_on_sample)
    except Exception as e:
        bar.empty(); status.empty(); detail.empty()
        st.error(f"Monte Carlo failed: {e}")
        st.stop()

    bar.empty(); status.empty(); detail.empty()

    if mc["dp"].size == 0:
        st.error("Every sample failed. Widen or correct the priors.")
        st.stop()

    st.session_state["unc_mc"] = mc
    st.session_state["unc_base"] = base_mc
    st.session_state["unc_inp"] = inp
    st.session_state["unc_priors"] = dict(priors)

# -- Results ----------------------------------------------------------------
mc = st.session_state.get("unc_mc")
if mc:
    base_mc = st.session_state.get("unc_base")
    inp = st.session_state["unc_inp"]
    n_ok = len(mc["params"])

    st.markdown('<div class="section-label">▌ RESULT</div>',
                unsafe_allow_html=True)

    rf_ceiling = max_recovery_factor(inp["S_inj_r"],
                                     inp["S_disp_r"]) * 100.0
    failed_note = (f" · <b>failed:</b> <code>{mc['n_failed']}</code>"
                   if mc["n_failed"] else "")
    st.markdown(
        f'<div class="metric-card">'
        f'<b>Samples:</b> <code>{n_ok}</code> completed{failed_note} · '
        f'<b>forward call:</b> '
        f'<code>{mc["forward_time_s"]:.2f} s</code> · '
        f'<b>recovery ceiling:</b> '
        f'<code>{rf_ceiling:.1f}% OOIP</code> (mobile fraction)<br>'
        f'Compare the interval widths in the table below: a narrow band '
        f'on a quantity the parameters were fitted to, beside a wide '
        f'band on one they were not, is the cost of the uncertainty.'
        f'</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-label">▌ SUMMARY</div>',
                unsafe_allow_html=True)
    summary = summary_table(mc)
    st.dataframe(summary, hide_index=True)

    # dP envelope
    med, lo, hi = percentile_band(mc["dp"])
    show_chart(
        render_chart_html(build_dp_envelope(mc["t_grid"], med, lo, hi)),
        height=460)

    # Saturation profile envelope at a chosen time
    st.markdown('<div class="section-label">▌ SATURATION PROFILE</div>',
                unsafe_allow_html=True)
    t_grid = mc["t_grid"]
    idx = st.slider(
        "Time [min]", 0, len(t_grid) - 1, len(t_grid) - 1,
        key="unc_tidx",
        format="%d",
        help="Index into the snapshot times; the chart title shows the "
             "actual time in minutes.",
    )
    pmed, plo, phi = percentile_band(mc["profiles"][:, idx, :])
    show_chart(
        render_chart_html(build_profile_envelope(
            mc["x_cm"], pmed, plo, phi, float(t_grid[idx]))),
        height=450)

    # Histograms
    st.markdown('<div class="section-label">▌ DISTRIBUTIONS</div>',
                unsafe_allow_html=True)
    h1, h2 = st.columns(2)
    with h1:
        show_chart(
            render_chart_html(build_histogram(
                mc["bt_time"], "Breakthrough time",
                "Breakthrough time [min]", unit="min",
                reference=(base_mc or {}).get("bt_time"),
                reference_label="base case")),
            height=400)
    with h2:
        show_chart(
            render_chart_html(build_histogram(
                mc["rf_final"] * 100.0, "Recovery factor",
                "Recovery [% OOIP]", unit="% OOIP",
                color="#FB923C",
                reference=(base_mc or {}).get("rf"),
                reference_label="base case")),
            height=400)

    st.caption("Recovery factor is the fraction of the displaced phase "
               "initially in the core that has been produced (% OOIP), "
               "the standard core-flood convention. Its ceiling is the "
               "mobile fraction, since the residual displaced phase "
               "cannot be produced.")

    # Export
    st.markdown('<div class="section-label">▌ SAMPLES</div>',
                unsafe_allow_html=True)
    samples_df = samples_table(mc)
    st.dataframe(samples_df.head(50), hide_index=True)
    if len(samples_df) > 50:
        st.caption(f"Showing the first 50 of {len(samples_df)} samples; "
                   f"the download has all of them.")
    st.download_button(
        "⬇  Download samples (.csv)",
        data=samples_df.to_csv(index=False).encode("utf-8"),
        file_name="uncertainty_samples.csv",
        mime="text/csv", key="unc_download",
    )