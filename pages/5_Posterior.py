"""
CoreFlood Lab — Posterior (Step 3.3).

Samples every kr parameter set consistent with the pressure data, weighted
by how well it fits (Bayesian posterior, emcee's affine-invariant ensemble
sampler). Steps 3.1 and 3.2 approximated the uncertainty by the spread of a
few optimizers; this page measures it.

The dataset is the one from the last Comparison run in this session, so
the likelihood matches the optimizers' objective function exactly. The
app runs short previews; converged chains take hours and are run on your
own computer with tools/run_posterior.py, then uploaded here.
"""

import os
import tempfile
import time

import numpy as np
import pandas as pd
import streamlit as st

from utils.ui import inject_shared_css, render_header
from utils.plotting import render_chart_html, show_chart
from utils.posterior import (
    problem_from_comparison, run_chain, chain_arrays, diagnose,
    flat_samples, summary_rows, correlation_matrix, estimate_minutes,
    load_h5, CONVERGENCE_FACTOR, SIGMA_NAME, DEFAULT_MOVES, MOVE_LABELS,
)
from utils.posterior_plots import build_corner, build_traces
from utils.forecast import (
    DEFAULT_DRAWS, interval, kr_bands, posterior_prediction,
)
from utils.forecast_plots import build_kr_band_chart, build_prediction_chart
from utils.uncertainty import screen_runs_by_fit

st.set_page_config(
    page_title="CoreFlood Lab — Posterior",
    page_icon="🛢️",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_shared_css()
render_header("CoreFlood Lab — Posterior (MCMC)")

st.markdown(
    '<div class="info-box">Instead of a few optimizer answers, this page '
    'maps <b>every</b> parameter set that fits the pressure data, weighted '
    'by how well it fits. A wide range on a parameter means the data '
    'cannot pin it down; a diagonal cloud between two parameters means '
    'they trade off against each other.</div>',
    unsafe_allow_html=True,
)

CLOUD_WALL_MIN = 20.0       # stay well inside Streamlit Cloud's ~30 min wall

# -- Source: last Comparison run in this session --------------------------------
cmp_data = st.session_state.get("cmp_data")
cmp_runs = st.session_state.get("cmp_runs")
cmp_mask = st.session_state.get("cmp_mask")
cmp_inp = st.session_state.get("cmp_inp")

st.markdown('<div class="section-label">▌ DATASET</div>',
            unsafe_allow_html=True)

# Forecast test (Step 3.4): fit only the history period, hold out the rest.
t_split = None
if cmp_data and cmp_runs and cmp_mask and cmp_inp:
    _t_end = float(max(cmp_data["t_min"]))
    hold_out = st.checkbox(
        "Hold out the later data to test a forecast",
        value=False, key="post_holdout",
        help="Blind test, as in history matching: the chain is fitted only "
             "to the points up to the split time, and the later points are "
             "kept back to check the forecast in 'Posterior prediction' "
             "below.")
    if hold_out:
        t_split = st.number_input(
            "History period ends at [min]", min_value=0.0,
            max_value=_t_end, value=round(0.25 * _t_end, 2), step=0.5,
            key="post_t_split",
            help="Points up to this time are fitted; later ones are held "
                 "out. The forecast is most informative when the split "
                 "falls after breakthrough.")

problem = None
if cmp_data and cmp_runs and cmp_mask and cmp_inp:
    try:
        problem = problem_from_comparison(cmp_inp, cmp_data, cmp_runs,
                                          cmp_mask, t_split=t_split)
    except ValueError as e:
        st.error(f"Could not set up the posterior from the Comparison "
                 f"run: {e}")

if problem is None:
    st.markdown(
        '<div class="warn-box">No Comparison run in this session. Run the '
        '<b>Comparison</b> page first (open it from the sidebar, not by '
        'typing the address, so the session is kept). If you ran one '
        'before this page existed, run it once more — it now also saves '
        'the exact inputs the fits used. You can still view a chain from '
        'your computer under <b>Long run</b> below.</div>',
        unsafe_allow_html=True,
    )
else:
    noise = (f"known, σ = <code>{problem.sigma_known:.4g} mbar</code> "
             f"(synthetic data)" if not problem.sample_sigma else
             f"unknown — sampled as an extra parameter, starting from "
             f"σ ≈ <code>{problem.sigma_hat:.4g} mbar</code> (best fit)")
    start_str = ", ".join(f"<b>{n}</b>=<code>{problem.start_params[n]:.4g}"
                          f"</code>" for n in problem.free_names)
    st.markdown(
        f'<div class="metric-card">'
        + (f'<b>Points fitted:</b> <code>{problem.n}</code> of '
           f'<code>{problem.t_all.size}</code> (t ≤ '
           f'<code>{problem.t_split:g} min</code>; the remaining '
           f'<code>{problem.t_all.size - problem.n}</code> are held out) · '
           if problem.t_split is not None else
           f'<b>Points:</b> <code>{problem.n}</code> · ')
        + f'<b>model:</b> <code>{problem.model_name}</code> · '
        f'<b>sampled:</b> {", ".join(problem.display_names)}<br>'
        f'<b>Noise:</b> {noise}<br>'
        f'<b>Walkers start near the best optimizer fit:</b> {start_str}'
        f'</div>',
        unsafe_allow_html=True,
    )

# -- Short in-app run -------------------------------------------------------------
if problem is not None:
    st.markdown('<div class="section-label">▌ QUICK RUN (PREVIEW)</div>',
                unsafe_allow_html=True)

    # One forward call, timed, to size the run. Cached per dataset.
    sig = (problem.n, tuple(problem.free_names),
           float(np.sum(problem.dp)), problem.sigma_hat)
    if st.session_state.get("post_fwd_sig") != sig:
        t0 = time.perf_counter()
        try:
            problem.sse(problem.start_params)
            st.session_state["post_fwd_time"] = time.perf_counter() - t0
        except Exception as e:
            st.session_state["post_fwd_time"] = None
            st.error(f"The forward model fails at the starting point: {e}")
        st.session_state["post_fwd_sig"] = sig
    fwd = st.session_state.get("post_fwd_time")

    min_walkers = 2 * problem.ndim
    c1, c2, c3 = st.columns(3)
    with c1:
        nwalkers = st.number_input(
            "Walkers", min_walkers, 64, max(16, min_walkers), 2,
            key="post_walkers",
            help=f"At least 2 × the number of sampled parameters "
                 f"({min_walkers}). More walkers explore better but each "
                 f"step costs one forward run per walker.")
    with c2:
        nsteps = st.number_input(
            "Steps", 20, 2000, 200, 20, key="post_steps",
            help="A converged chain needs about 50 autocorrelation times "
                 "— usually thousands of steps. Use the long run for that.")
    with c3:
        seed = st.number_input("Random seed", 0, 9999, 0, 1,
                               key="post_seed")

    est = estimate_minutes(nwalkers, nsteps, fwd) if fwd else None
    if est is not None:
        st.caption(f"Forward run: {fwd:.2f} s → estimated "
                   f"{est:.1f} min for {int(nwalkers)} walkers × "
                   f"{int(nsteps)} steps.")
    too_long = est is not None and est > CLOUD_WALL_MIN
    if too_long:
        st.markdown(
            f'<div class="error-box">⛔ About {est:.0f} min — too long for '
            f'the hosted app, which stops scripts after about 30 min. '
            f'Reduce walkers or steps, or use the long run below.</div>',
            unsafe_allow_html=True)

    run_clicked = st.button("▶  Run preview chain", type="primary",
                            disabled=(fwd is None or too_long),
                            key="post_run")

    if run_clicked:
        status = st.empty()
        bar = st.progress(0.0)
        t_start = time.perf_counter()
        every = max(1, int(nsteps) // 40)

        def _on_step(i, n, sampler):
            if i != 1 and i % every and i != n:
                return
            el = time.perf_counter() - t_start
            eta = el / i * (n - i)
            acc = float(np.mean(sampler.acceptance_fraction))
            bar.progress(min(i / n, 1.0))
            status.markdown(
                f'<div class="metric-card">Step <code>{i}</code> of '
                f'<code>{n}</code> · acceptance <code>{acc:.2f}</code> · '
                f'elapsed <code>{int(el // 60)}m {int(el % 60):02d}s</code>'
                f' · remaining ≈ <code>{int(eta // 60)}m '
                f'{int(eta % 60):02d}s</code></div>',
                unsafe_allow_html=True)

        try:
            sampler = run_chain(problem, int(nwalkers), int(nsteps),
                                seed=int(seed), on_step=_on_step,
                                moves=DEFAULT_MOVES)
        except Exception as e:
            bar.empty(); status.empty()
            st.error(f"Sampling failed: {e}")
            st.stop()
        bar.empty(); status.empty()
        st.session_state["post_result"] = {
            "problem": problem, "arrays": chain_arrays(sampler),
            "moves": DEFAULT_MOVES,
            "source": (f"preview run in the app (seed {int(seed)}, "
                       f"{int(nwalkers)} walkers × {int(nsteps)} steps, "
                       f"{MOVE_LABELS[DEFAULT_MOVES]})"),
        }

# -- Long run on your own computer -----------------------------------------------
st.markdown('<div class="section-label">▌ LONG RUN (YOUR COMPUTER)</div>',
            unsafe_allow_html=True)
st.caption(
    "A converged chain takes hours. Download the problem file, run "
    "tools/run_posterior.py on your computer (it uses several CPU cores, "
    "saves every step and can resume), then upload the .h5 file it writes.")

lc1, lc2 = st.columns(2)
with lc1:
    if problem is not None:
        st.download_button(
            "⬇  Download problem file (.json)",
            data=problem.to_json().encode("utf-8"),
            file_name="posterior_problem.json", mime="application/json",
            key="post_dl_problem")
        st.code("python tools/run_posterior.py posterior_problem.json",
                language="powershell")
    else:
        st.caption("Run the Comparison page first to export a problem.")
with lc2:
    up = st.file_uploader("Upload a finished chain (.h5)", type=["h5"],
                          key="post_upload")
    if up is not None:
        key = (up.name, up.size)
        if st.session_state.get("post_upload_key") != key:
            tmp = None
            try:
                with tempfile.NamedTemporaryFile(suffix=".h5",
                                                 delete=False) as f:
                    f.write(up.getbuffer())
                    tmp = f.name
                prob_f, arrays_f = load_h5(tmp)
                st.session_state["post_result"] = {
                    "problem": prob_f, "arrays": arrays_f,
                    "moves": arrays_f.get("moves", "stretch"),
                    "source": (f"file {up.name} ("
                               f"{MOVE_LABELS.get(arrays_f.get('moves'), 'stretch move')})"),
                }
                st.session_state["post_upload_key"] = key
            except Exception as e:
                st.error(f"Could not read that file: {e}")
            finally:
                if tmp and os.path.exists(tmp):
                    os.remove(tmp)

# -- Results ------------------------------------------------------------------------
res = st.session_state.get("post_result")
if res:
    prob, arrays = res["problem"], res["arrays"]
    diag = diagnose(arrays)
    samples = prob.to_display(flat_samples(arrays, diag))
    names = prob.display_names

    st.markdown('<div class="section-label">▌ CONVERGENCE</div>',
                unsafe_allow_html=True)
    spt = diag["steps_per_tau"]
    acc = diag["accept_mean"]
    # emcee's published rule of thumb (Foreman-Mackey et al. 2013,
    # after Gelman, Roberts & Gilks 1996) is 0.2-0.5. The stretch move
    # has no step size to tune, so a value somewhat above 0.5 is not a
    # fault in itself; the autocorrelation time is what decides whether
    # the chain is long enough. Only a value near either extreme is a
    # real warning sign.
    # DE moves scale their jump by 2.38/sqrt(2 d), the random-walk
    # optimal-scaling rule, which aims at an acceptance near 0.23; values
    # around 0.2 are therefore what they should give.
    moves_used = res.get("moves", "stretch")
    if moves_used == "de" and 0.15 <= acc <= 0.5:
        acc_note = ("normal for DE moves, whose step size aims at "
                    "about 0.23")
    elif moves_used == "de" and acc < 0.15:
        acc_note = "low even for DE moves — τ will be long"
    elif 0.2 <= acc <= 0.5:
        acc_note = "within emcee's suggested 0.2–0.5"
    elif 0.5 < acc <= 0.7:
        acc_note = ("a little above emcee's suggested 0.2–0.5 — normal "
                    "for this sampler; τ decides convergence")
    elif acc < 0.2:
        acc_note = "low — walkers rarely move; τ will be long"
    else:
        acc_note = ("very high — nearly every step is accepted, so "
                    "the data barely constrains some direction")
    if diag["converged"]:
        verdict = (f'<span style="color:#16A34A"><b>Converged</b></span> — '
                   f'chain is {spt:.0f} autocorrelation times long '
                   f'(target {CONVERGENCE_FACTOR}).')
    else:
        verdict = (f'<span style="color:#DC2626"><b>Not converged — '
                   f'preview only.</b></span> The chain is '
                   f'{spt:.1f} autocorrelation times long; '
                   f'{CONVERGENCE_FACTOR} are needed. Treat the ranges '
                   f'below as indicative and use the long run for '
                   f'results you report.' if np.isfinite(spt) else
                   '<span style="color:#DC2626"><b>Too short to judge '
                   '— preview only.</b></span>')
    st.markdown(
        f'<div class="metric-card"><b>Source:</b> {res["source"]} · '
        f'<b>steps:</b> <code>{diag["n_steps"]}</code> · '
        f'<b>walkers:</b> <code>{diag["n_walkers"]}</code> · '
        f'<b>autocorrelation time τ:</b> <code>'
        f'{diag["tau_max"]:.1f}</code> steps · '
        f'<b>acceptance:</b> <code>{acc:.2f}</code> ({acc_note})<br>'
        f'{verdict}<br>'
        f'<span style="color:#6B7785">Burn-in discarded: '
        f'{diag["burn"]} steps · thinning: every {diag["thin"]} · '
        f'samples used: {samples.shape[0]}</span></div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-label">▌ PARAMETER RANGES</div>',
                unsafe_allow_html=True)
    rows = summary_rows(prob, samples)
    df = pd.DataFrame(rows)

    # Beside the posterior, the range the Δχ²-screened optimizers gave —
    # only meaningful when this result comes from this session's dataset.
    if res["source"].startswith("preview") and cmp_runs and cmp_mask:
        scr = screen_runs_by_fit(cmp_runs, sum(1 for m in cmp_mask if m))
        kept = scr["kept"]
        if kept:
            opt_rng = []
            for name in df["parameter"]:
                if name == SIGMA_NAME:
                    opt_rng.append("—")
                    continue
                v = [r["fitted_params"][name] for r in kept]
                opt_rng.append(f"{min(v):.4g} – {max(v):.4g}")
            df["optimizers (Δχ²-screened)"] = opt_rng

    show = df.rename(columns={
        "parameter": "Parameter", "median": "Median",
        "p5": "5%", "p95": "95%",
        "width_pct_of_median": "90% width [% of median]",
        "truth": "Truth", "truth_inside_90pct": "Truth inside 90%?"})
    st.dataframe(show, hide_index=True,
                 column_config={c: st.column_config.NumberColumn(
                     format="%.4g") for c in
                     ["Median", "5%", "95%", "Truth"] if c in show},
                 )
    st.caption("90% credible interval: given the data and the model, the "
               "parameter lies in this range with 90% probability.")

    truth = prob.truth_params
    show_chart(render_chart_html(build_corner(
        samples, names,
        truth={n: truth[n] for n in names if truth and n in truth})),
        height=max(560, 190 * len(names)) + 40)

    st.markdown('<div class="section-label">▌ CORRELATIONS</div>',
                unsafe_allow_html=True)
    corr = correlation_matrix(samples)
    st.dataframe(pd.DataFrame(corr, index=names, columns=names).round(2))
    st.caption("+1 or −1: the two parameters move together and the data "
               "cannot separate them. Near 0: independent.")

    with st.expander("Walker paths (visual convergence check)",
                     expanded=False):
        show_chart(render_chart_html(build_traces(
            prob.to_display(arrays["chain"]), names, diag["burn"])),
            height=max(460, 150 * len(names)) + 40)

    flat_df = pd.DataFrame(samples, columns=names)
    st.download_button(
        "⬇  Download posterior samples (.csv)",
        data=flat_df.to_csv(index=False).encode("utf-8"),
        file_name="posterior_samples.csv", mime="text/csv",
        key="post_dl_samples")

    # -- Posterior prediction and forecast test (Step 3.4) -------------------
    st.markdown('<div class="section-label">▌ POSTERIOR PREDICTION</div>',
                unsafe_allow_html=True)
    held_txt = (f" The chain was fitted to t ≤ {prob.t_split:g} min only; "
                f"the later points test the forecast."
                if prob.t_split is not None else "")
    st.caption(
        f"Runs {DEFAULT_DRAWS} posterior draws through the simulator and "
        f"shows the spread of the predicted pressure drop, breakthrough, "
        f"recovery and kr curves.{held_txt}")
    pred_key = id(res)
    stored = st.session_state.get("post_pred")
    if stored and stored.get("key") != pred_key:
        stored = None
    if st.button(f"▶  Compute prediction ({DEFAULT_DRAWS} forward runs)",
                 key="post_pred_run"):
        pbar = st.progress(0.0)
        pstat = st.empty()
        t0p = time.perf_counter()

        def _on_pred(i, n):
            if i == 1 or i % max(1, n // 40) == 0 or i == n:
                el = time.perf_counter() - t0p
                pbar.progress(min(i / n, 1.0))
                pstat.markdown(
                    f'<div class="metric-card">forward run <code>{i}</code>'
                    f' of <code>{n}</code> · about '
                    f'<code>{int(el / i * (n - i))} s</code> left</div>',
                    unsafe_allow_html=True)

        try:
            with st.spinner("Running posterior draws forward…"):
                pred = posterior_prediction(res, DEFAULT_DRAWS, seed=0,
                                            on_sample=_on_pred)
                kb = kr_bands(pred)
            stored = {"key": pred_key, "pred": pred, "kr": kb}
            st.session_state["post_pred"] = stored
        except Exception as e:
            st.error(f"Prediction failed: {e}")
        finally:
            pbar.empty(); pstat.empty()

    if stored:
        pred, kb = stored["pred"], stored["kr"]
        show_chart(build_prediction_chart(pred), height=500)
        st.caption(
            "Dark band: spread of the simulated curves (parameter "
            "uncertainty). Light band: the same with measurement noise "
            "added — where a repeat measurement would fall 90% of the "
            "time; measured points are judged against this one.")

        bt = interval(pred["bt_time"])
        rf = interval(pred["rf_final"] * 100.0)
        n_bt = int(np.sum(np.isfinite(pred["bt_time"])))
        st.dataframe(pd.DataFrame([
            {"Quantity": "Breakthrough time [min]", "Median": bt[0],
             "5%": bt[1], "95%": bt[2],
             "Note": (f"{n_bt} of {pred['n_ok']} draws break through"
                      if n_bt < pred["n_ok"] else "")},
            {"Quantity": "Recovery at end [% of displaced phase]",
             "Median": rf[0], "5%": rf[1], "95%": rf[2], "Note": ""},
        ]), hide_index=True,
            column_config={c: st.column_config.NumberColumn(format="%.4g")
                           for c in ("Median", "5%", "95%")})

        rows = []
        for label, sc in (("History (fitted)", pred["score_history"]),
                          ("Held out (forecast)", pred["score_heldout"])):
            if sc:
                rows.append({
                    "Points": label, "n": sc["n"],
                    "Inside 90% band": f"{sc['coverage'] * 100:.0f}%",
                    "CRPS, posterior [mbar]": sc["crps"],
                    "Abs. error, best fit [mbar]": sc["map_mae"]})
        if rows:
            st.markdown('<div class="section-label">▌ FORECAST SCORE</div>',
                        unsafe_allow_html=True)
            st.dataframe(pd.DataFrame(rows), hide_index=True,
                         column_config={c: st.column_config.NumberColumn(
                             format="%.4g") for c in (
                             "CRPS, posterior [mbar]",
                             "Abs. error, best fit [mbar]")})
            st.caption(
                "Inside 90% band: about 90% means the uncertainty is "
                "honest; much less means the forecast is overconfident. "
                "CRPS (continuous ranked probability score, lower is "
                "better) rewards a band that is centred and narrow; for a "
                "single best-fit curve it equals the absolute error, so "
                "the last two columns compare directly.")
        if pred["n_failed"]:
            st.caption(f"{pred['n_failed']} draws failed in the simulator "
                       f"and were left out.")

        show_chart(build_kr_band_chart(
            kb, prob.inp["injected"]["name"],
            prob.inp["displaced"]["name"]), height=460)