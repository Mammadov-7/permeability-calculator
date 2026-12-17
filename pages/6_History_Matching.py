"""
CoreFlood Lab — History Matching (Step 3.4).

History matching as reservoir engineers know it: adjust the model until it
reproduces the measured history, then use it to forecast. Two things
follow established practice:

  - The match produces an ensemble of matched models, not one (CMG CMOST's
    Bayesian engine "identifies an ensemble of probable history matches").
    Here the ensemble is the MCMC posterior of the kr parameters, fitted to
    the history period only.
  - The forecast is tested blind: the later part of the record is held
    out of the match and used only to grade the forecast (coverage of the
    90% band and CRPS; see utils/forecast.py).
  - Prediction from the matched ensemble lives here only, as in CMOST,
    where the history-matching study feeds the probabilistic forecast.
    With the history set to the whole record (or a whole-record chain
    loaded from the Posterior page) step 3 becomes a fit check.

The dataset is the one from the last Comparison run in this session, as
on the Posterior page. Long matches run on your own computer with
tools/run_posterior.py; the history period travels inside the problem
file.
"""

import os
import tempfile
import time

import numpy as np
import pandas as pd
import streamlit as st

from utils.ui import inject_shared_css, render_header
from utils.plotting import show_chart
from utils.posterior import (
    problem_from_comparison, run_chain, chain_arrays, diagnose,
    flat_samples, summary_rows, estimate_minutes, load_h5,
    CONVERGENCE_FACTOR, DEFAULT_MOVES, MOVE_LABELS, acceptance_note,
)
from utils.forecast import DEFAULT_DRAWS
from utils.forecast_plots import build_split_chart
from utils.forecast_ui import run_prediction, show_prediction

st.set_page_config(
    page_title="CoreFlood Lab — History Matching",
    page_icon="🛢️",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_shared_css()
render_header("CoreFlood Lab — History Matching")

st.markdown(
    '<div class="info-box">Split the measured record in two. The '
    '<b>history</b> is used to match the model: every kr parameter set that '
    'reproduces it within the measurement noise is kept, so you get an '
    'ensemble of matched models instead of one. The ensemble then '
    '<b>forecasts</b> the rest of the record, which the match never saw — '
    'a blind test of whether the matched models can be trusted.</div>',
    unsafe_allow_html=True,
)

CLOUD_WALL_MIN = 20.0       # stay well inside Streamlit Cloud's ~30 min wall

cmp_data = st.session_state.get("cmp_data")
cmp_runs = st.session_state.get("cmp_runs")
cmp_mask = st.session_state.get("cmp_mask")
cmp_inp = st.session_state.get("cmp_inp")
have_data = bool(cmp_data and cmp_runs and cmp_mask and cmp_inp)

# -- 1. History period ------------------------------------------------------------
st.markdown('<div class="section-label">▌ 1 · HISTORY PERIOD</div>',
            unsafe_allow_html=True)

problem = None
if not have_data:
    st.markdown(
        '<div class="warn-box">No dataset in this session. Run the '
        '<b>Comparison</b> page first (open it from the sidebar, not by '
        'typing the address, so the session is kept) — its dataset and '
        'best fit are used here. You can still load a finished long match '
        'in step 2.</div>', unsafe_allow_html=True)
else:
    t_all = np.asarray(cmp_data["t_min"], dtype=float)
    t_end = float(t_all.max())
    t_split = st.number_input(
        "History period ends at [min]", min_value=0.0, max_value=t_end,
        value=round(0.25 * t_end, 2), step=0.5, key="hm_t_split",
        help="Points up to this time are matched; later points are held "
             "out to test the forecast. A forecast is only reliable once "
             "breakthrough falls inside the history period. Set it to the "
             "end of the record to match every point; step 3 then checks "
             "the fit instead of a forecast.")
    show_chart(build_split_chart(t_all, cmp_data["dp_measured"], t_split),
               height=410)
    try:
        problem = problem_from_comparison(cmp_inp, cmp_data, cmp_runs,
                                          cmp_mask, t_split=t_split)
    except ValueError as e:
        st.error(str(e))
    if problem is not None and problem.t_split is None:
        st.markdown(
            '<div class="info-box">The history period covers the whole '
            'record: every point is matched and nothing is held out. Step 3 '
            'then shows how well the matched models fit the data (a fit '
            'check) instead of testing a forecast.</div>',
            unsafe_allow_html=True)

# -- 2. Run history matching ------------------------------------------------------
st.markdown('<div class="section-label">▌ 2 · RUN HISTORY MATCHING</div>',
            unsafe_allow_html=True)

if problem is not None:
    sig = (problem.n, problem.t_split, tuple(problem.free_names),
           float(np.sum(problem.dp)))
    if st.session_state.get("hm_fwd_sig") != sig:
        t0 = time.perf_counter()
        try:
            problem.sse(problem.start_params)
            st.session_state["hm_fwd_time"] = time.perf_counter() - t0
        except Exception as e:
            st.session_state["hm_fwd_time"] = None
            st.error(f"The simulator fails at the starting point: {e}")
        st.session_state["hm_fwd_sig"] = sig
    fwd = st.session_state.get("hm_fwd_time")

    with st.expander("Settings", expanded=False):
        min_walkers = 2 * problem.ndim
        c1, c2, c3 = st.columns(3)
        with c1:
            nwalkers = st.number_input(
                "Walkers", min_walkers, 64, max(16, min_walkers), 2,
                key="hm_walkers",
                help="Parallel chains that explore the parameter space "
                     "together. Each step costs one simulation per walker.")
        with c2:
            nsteps = st.number_input(
                "Steps", 20, 2000, 200, 20, key="hm_steps",
                help="A full match needs about 50 autocorrelation times — "
                     "usually a few thousand steps. Use the long run for "
                     "results you report.")
        with c3:
            seed = st.number_input("Random seed", 0, 9999, 0, 1,
                                   key="hm_seed")
    est = estimate_minutes(nwalkers, nsteps, fwd) if fwd else None
    too_long = est is not None and est > CLOUD_WALL_MIN
    if est is not None:
        st.caption(f"{int(nwalkers)} walkers × {int(nsteps)} steps ≈ "
                   f"{est:.1f} min. This in-app run is a quick preview; "
                   f"for a converged match use the long run below.")
    if too_long:
        st.markdown(
            f'<div class="error-box">⛔ About {est:.0f} min — too long for '
            f'the hosted app. Reduce walkers or steps in Settings, or use '
            f'the long run.</div>', unsafe_allow_html=True)

    if st.button("▶  Run history matching", type="primary",
                 disabled=(fwd is None or too_long), key="hm_run"):
        bar = st.progress(0.0)
        card = st.empty()
        t_start = time.perf_counter()
        every = max(1, int(nsteps) // 40)

        def _on_step(i, n, sampler):
            if i != 1 and i % every and i != n:
                return
            el = time.perf_counter() - t_start
            left = el / i * (n - i)
            bar.progress(min(i / n, 1.0))
            card.markdown(
                f'<div class="metric-card">step <code>{i}</code> of '
                f'<code>{n}</code> · elapsed <code>{int(el // 60)}m '
                f'{int(el % 60):02d}s</code> · about <code>'
                f'{int(left // 60)}m {int(left % 60):02d}s</code> left'
                f'</div>', unsafe_allow_html=True)

        try:
            sampler = run_chain(problem, int(nwalkers), int(nsteps),
                                seed=int(seed), on_step=_on_step,
                                moves=DEFAULT_MOVES)
            st.session_state["hm_result"] = {
                "problem": problem, "arrays": chain_arrays(sampler),
                "moves": DEFAULT_MOVES,
                "source": (f"quick run in the app (seed {int(seed)}, "
                           f"{int(nwalkers)} walkers × {int(nsteps)} steps)"),
            }
            st.session_state.pop("hm_pred", None)
        except Exception as e:
            st.error(f"History matching failed: {e}")
        finally:
            bar.empty()
            card.empty()

with st.expander("Long run on your computer", expanded=False):
    st.caption(
        "A converged match takes 15–60 min on a desktop. Download the "
        "problem file (it contains the history period), run it with the "
        "command below from the project folder, then load the .h5 file it "
        "writes.")
    lc1, lc2 = st.columns(2)
    with lc1:
        if problem is not None:
            st.download_button(
                "⬇  Download history-matching problem (.json)",
                data=problem.to_json().encode("utf-8"),
                file_name="history_matching_problem.json",
                mime="application/json", key="hm_dl_problem")
            st.code("python tools/run_posterior.py "
                    "history_matching_problem.json --workers 6",
                    language="powershell")
        else:
            st.caption("Set a history period above to export a problem.")
    with lc2:
        up = st.file_uploader(
            "Load a finished match (.h5)", type=["h5"], key="hm_upload",
            help="A file written by tools/run_posterior.py, from this page "
                 "or the Posterior page. A whole-record file from the "
                 "Posterior page gives a fit check in step 3.")
        if up is not None:
            key = (up.name, up.size)
            if st.session_state.get("hm_upload_key") != key:
                tmp = None
                try:
                    with tempfile.NamedTemporaryFile(suffix=".h5",
                                                     delete=False) as f:
                        f.write(up.getbuffer())
                        tmp = f.name
                    prob_f, arrays_f = load_h5(tmp)
                    st.session_state["hm_result"] = {
                        "problem": prob_f, "arrays": arrays_f,
                        "moves": arrays_f.get("moves", "stretch"),
                        "source": f"file {up.name}",
                    }
                    st.session_state.pop("hm_pred", None)
                    st.session_state["hm_upload_key"] = key
                except Exception as e:
                    st.error(f"Could not read that file: {e}")
                finally:
                    if tmp and os.path.exists(tmp):
                        os.remove(tmp)

res = st.session_state.get("hm_result")
if res:
    prob, arrays = res["problem"], res["arrays"]
    diag = diagnose(arrays)
    samples = prob.to_display(flat_samples(arrays, diag))
    spt, acc = diag["steps_per_tau"], diag["accept_mean"]
    if diag["converged"]:
        verdict = (f'<span style="color:#16A34A"><b>Converged</b></span> — '
                   f'{spt:.0f} autocorrelation times (target '
                   f'{CONVERGENCE_FACTOR}).')
    else:
        verdict = (f'<span style="color:#DC2626"><b>Not converged — quick '
                   f'preview.</b></span> {spt:.1f} autocorrelation times '
                   f'of {CONVERGENCE_FACTOR} needed; use the long run for '
                   f'results you report.' if np.isfinite(spt) else
                   '<span style="color:#DC2626"><b>Too short to judge.'
                   '</b></span>')
    ts_txt = (f"t ≤ <code>{prob.t_split:g} min</code> "
              f"(<code>{prob.n}</code> of <code>{prob.t_all.size}</code> "
              f"points)" if prob.t_split is not None else "whole record")
    st.markdown(
        f'<div class="metric-card"><b>Matched to:</b> {ts_txt} · '
        f'<b>source:</b> {res["source"]} · <b>{MOVE_LABELS.get(res.get("moves"), "stretch move")}</b> · '
        f'acceptance <code>{acc:.2f}</code> ({acceptance_note(acc, res.get("moves", "stretch"))})<br>'
        f'{verdict} <span style="color:#6B7785">Ensemble: '
        f'{samples.shape[0]} matched models.</span></div>',
        unsafe_allow_html=True)

    st.markdown('<div class="section-label">▌ MATCHED PARAMETER RANGES</div>',
                unsafe_allow_html=True)
    show = pd.DataFrame(summary_rows(prob, samples)).rename(columns={
        "parameter": "Parameter", "median": "Median", "p5": "5%",
        "p95": "95%", "width_pct_of_median": "90% width [% of median]",
        "truth": "Truth", "truth_inside_90pct": "Truth inside 90%?"})
    st.dataframe(show, hide_index=True,
                 column_config={c: st.column_config.NumberColumn(
                     format="%.4g") for c in
                     ["Median", "5%", "95%", "Truth"] if c in show})
    st.caption("Every parameter set in these ranges reproduces the history "
               "within the measurement noise.")

# -- 3. Run forecast (or fit check) ------------------------------------------------
has_split = bool(res) and res["problem"].t_split is not None
step3 = "RUN FORECAST" if (has_split or not res) else "RUN FIT CHECK"
st.markdown(f'<div class="section-label">▌ 3 · {step3}</div>',
            unsafe_allow_html=True)
if not res:
    st.caption("Run history matching first.")
else:
    if has_split:
        st.caption(
            f"Runs {DEFAULT_DRAWS} matched models over the whole record and "
            f"compares their forecast with the held-out data.")
        label = f"▶  Run forecast ({DEFAULT_DRAWS} simulations)"
    else:
        st.caption(
            f"This match used the whole record, so nothing is held out. "
            f"Runs {DEFAULT_DRAWS} matched models and checks how well they "
            f"fit the data, with the spread of breakthrough, recovery and "
            f"kr curves.")
        label = f"▶  Run fit check ({DEFAULT_DRAWS} simulations)"
    stored = st.session_state.get("hm_pred")
    if stored and stored.get("key") != id(res):
        stored = None
    if st.button(label, type="primary", key="hm_forecast"):
        out = run_prediction(res, "Running the matched models forward…")
        if out:
            stored = {"key": id(res), **out}
            st.session_state["hm_pred"] = stored
    if stored:
        show_prediction(stored, res["problem"], forecast_mode=has_split)