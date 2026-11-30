"""
Monte Carlo forward uncertainty propagation (Step 3.2).

Step 3.1 runs the problem backwards: pressure data in, kr parameters out,
and it showed those parameters can land 20% from truth in either
direction while fitting the data perfectly. This module runs the problem
forwards: a RANGE of plausible kr parameters in, a range of predictions
out. No optimizer, so it is cheap — one forward call per sample.

The question it answers: given that the fitted parameters are uncertain
by some amount, how uncertain are the quantities an engineer actually
predicts from them?

Method
------
1. Each free parameter gets a prior — uniform (lo, hi) or Gaussian
   (mean, sd). Widths normally come from a Step 3.1 run: the spread the
   optimizers produced IS the uncertainty the data leaves behind.
2. Draw N samples by Latin hypercube in the unit cube, then map each
   coordinate through its prior's inverse CDF. LHS rather than plain
   random sampling because it covers each parameter's range evenly at
   small N, which matters at the 200 samples this is designed for.
3. Run the forward simulator once per sample.
4. Report percentile bands for dP(t) and the saturation profile, and
   distributions for breakthrough time and recovery factor.

Recovery factor
---------------
Reported as % OOIP — the fraction of the displaced phase originally in
the core that has been produced. This is the core-flood convention:
recovery is quoted against original oil in place while saturations are
quoted against pore volume. With S_disp = 1 - S_inj and the core
starting at S_inj = S_inj_r throughout,

    RF = (mean(S_inj) - S_inj_r) / (1 - S_inj_r)

Its ceiling is the mobile fraction (1 - S_disp_r - S_inj_r) / (1 -
S_inj_r), since the residual displaced phase cannot be produced.

Pure NumPy / SciPy / pandas; no Streamlit.
"""

import copy
import time

import numpy as np
import pandas as pd
from scipy.stats import qmc, norm

from utils.kr_models import get_model_class


PRIOR_KINDS = ["uniform", "gaussian"]


# -- Input preparation ------------------------------------------------------
def prepare_inputs(tp_inputs, force_pc_off=True, n_cells=None):
    """
    Copy of tp_inputs adjusted for Monte Carlo runs. Pc off by default:
    it multiplies the cost of every forward call by roughly ten, and the
    uncertainty being propagated is in kr, not Pc.
    """
    inp = copy.deepcopy(tp_inputs)
    if force_pc_off:
        inp["pc"]["enabled"] = False
    if n_cells is not None:
        inp["numerical"]["N_cells"] = int(n_cells)
    return inp


# -- Priors -----------------------------------------------------------------
def default_priors(model_cls, base_params, fit_mask, rel_width=0.20):
    """
    Build a starting prior set: uniform, +/- rel_width around each
    parameter's current value, clipped to the model's own bounds.

    A placeholder. Widths taken from an actual Step 3.1 run are far more
    defensible than a flat percentage, which is what priors_from_runs is
    for.
    """
    priors = {}
    for name, free in zip(model_cls.parameter_names, fit_mask):
        if not free:
            continue
        v = float(base_params[name])
        lo_b, hi_b = model_cls.parameter_bounds[name]
        priors[name] = {
            "kind": "uniform",
            "lo": float(max(v * (1.0 - rel_width), lo_b)),
            "hi": float(min(v * (1.0 + rel_width), hi_b)),
        }
    return priors


def priors_from_runs(runs, model_cls, fit_mask, pad_frac=0.10):
    """
    Build priors from a Step 3.1 comparison result: for each free
    parameter, a uniform prior spanning the range the optimizers landed
    in, widened by pad_frac of that range at each end.

    This is the honest version — the disagreement between optimizers that
    fit the data equally well IS the uncertainty the data leaves behind.
    Returns None if the runs carry no usable fits.
    """
    good = [r for r in runs if r.get("fitted_params")]
    if not good:
        return None

    priors = {}
    for name, free in zip(model_cls.parameter_names, fit_mask):
        if not free:
            continue
        vals = np.array([r["fitted_params"][name] for r in good],
                        dtype=float)
        lo, hi = float(np.min(vals)), float(np.max(vals))
        if hi <= lo:                       # all runs agreed exactly
            span = max(abs(lo) * 0.05, 1e-6)
            lo, hi = lo - span, hi + span
        else:
            pad = (hi - lo) * pad_frac
            lo, hi = lo - pad, hi + pad
        lo_b, hi_b = model_cls.parameter_bounds[name]
        priors[name] = {
            "kind": "uniform",
            "lo": float(max(lo, lo_b)),
            "hi": float(min(hi, hi_b)),
        }
    return priors


def sample_priors(priors, model_cls, n_samples, seed=0):
    """
    Latin hypercube draw from the priors. Returns a list of dicts, one
    per sample, each mapping parameter name to value. Gaussian draws are
    clipped to the model's parameter bounds.
    """
    names = list(priors.keys())
    sampler = qmc.LatinHypercube(d=len(names), seed=int(seed))
    u = sampler.random(int(n_samples))

    cols = {}
    for j, name in enumerate(names):
        p = priors[name]
        lo_b, hi_b = model_cls.parameter_bounds[name]
        if p["kind"] == "gaussian":
            # Avoid infinities at u = 0 or 1.
            uj = np.clip(u[:, j], 1e-6, 1.0 - 1e-6)
            vals = norm.ppf(uj, loc=p["mean"], scale=p["sd"])
        else:
            vals = p["lo"] + u[:, j] * (p["hi"] - p["lo"])
        cols[name] = np.clip(vals, lo_b, hi_b)

    return [{n: float(cols[n][i]) for n in names}
            for i in range(int(n_samples))]


# -- Running ----------------------------------------------------------------
def _recovery_factor(S_profile, S_inj_r):
    """
    Fraction of the displaced phase initially present that has been
    produced (% OOIP convention). Uniform grid, so a plain mean over
    cells is the volume average.
    """
    denom = 1.0 - float(S_inj_r)
    if denom <= 0.0:
        return float("nan")
    return float((np.mean(S_profile) - float(S_inj_r)) / denom)


def max_recovery_factor(S_inj_r, S_disp_r):
    """Ceiling on RF: the mobile fraction. Residual cannot be produced."""
    denom = 1.0 - float(S_inj_r)
    if denom <= 0.0:
        return float("nan")
    return float((1.0 - float(S_disp_r) - float(S_inj_r)) / denom)


def run_monte_carlo(inp, samples, on_sample=None):
    """
    Run the forward simulator once per sample.

    Returns dict:
        t_grid        common time axis [min]
        dp            (n_ok, n_times) simulated dP [mbar]
        x_cm          cell centres [cm]
        profiles      (n_ok, n_times, N) injected-phase saturation
        bt_time       breakthrough time per sample [min], NaN if none
        bt_pvi        breakthrough PVI per sample, NaN if none
        rf_final      recovery factor at the last time per sample
        params        list of the parameter dicts that ran
        n_failed      how many samples raised
        forward_time_s  mean wall time per forward call
    """
    from utils.twophase_solver import run_forward

    S_inj_r = inp["S_inj_r"]
    t_grid = None
    x_cm = None
    dp_rows, prof_rows, bt_t, bt_p, rf, ok_params = [], [], [], [], [], []
    n_failed = 0
    t_start = time.perf_counter()

    for i, p in enumerate(samples, start=1):
        if on_sample is not None:
            on_sample(i, len(samples))

        run_inputs = copy.deepcopy(inp)
        run_inputs["kr"]["params"] = {**inp["kr"]["params"], **p}
        try:
            res = run_forward(run_inputs)
        except Exception:
            n_failed += 1
            continue

        t = np.asarray(res["t_min"], dtype=float)
        d = np.asarray(res["dP_mbar"], dtype=float)
        prof = np.asarray(res["S_inj_profiles"], dtype=float)

        if t_grid is None:
            t_grid = t
            x_cm = np.asarray(res["x_cm"], dtype=float)

        # Runs share t_total and n_snapshots so their time axes normally
        # match exactly; interpolate anyway so a short run cannot
        # misalign the stack.
        if len(t) != len(t_grid) or not np.allclose(t, t_grid):
            d = np.interp(t_grid, t, d)
            prof = np.vstack([
                np.interp(t_grid, t, prof[:, c]) for c in range(prof.shape[1])
            ]).T

        dp_rows.append(d)
        prof_rows.append(prof)
        bt_t.append(np.nan if res["BT_time_min"] is None
                    else float(res["BT_time_min"]))
        bt_p.append(np.nan if res["BT_PVI"] is None
                    else float(res["BT_PVI"]))
        rf.append(_recovery_factor(prof[-1], S_inj_r))
        ok_params.append(p)

    n_ok = len(dp_rows)
    elapsed = time.perf_counter() - t_start

    return {
        "t_grid":         t_grid,
        "dp":             np.array(dp_rows) if n_ok else np.empty((0, 0)),
        "x_cm":           x_cm,
        "profiles":       np.array(prof_rows) if n_ok else np.empty((0, 0, 0)),
        "bt_time":        np.array(bt_t, dtype=float),
        "bt_pvi":         np.array(bt_p, dtype=float),
        "rf_final":       np.array(rf, dtype=float),
        "params":         ok_params,
        "n_failed":       n_failed,
        "forward_time_s": elapsed / max(len(samples), 1),
    }


# -- Reporting --------------------------------------------------------------
def percentile_band(rows, lo_pct=5.0, hi_pct=95.0):
    """Median plus a lower/upper percentile band down a stack of curves."""
    return (np.percentile(rows, 50.0, axis=0),
            np.percentile(rows, lo_pct, axis=0),
            np.percentile(rows, hi_pct, axis=0))


def _interval_row(label, vals, unit, lo_pct=5.0, hi_pct=95.0):
    v = np.asarray(vals, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"quantity": label, "unit": unit, "median": np.nan,
                "p5": np.nan, "p95": np.nan, "width_pct_of_median": np.nan,
                "n": 0}
    med = float(np.median(v))
    lo = float(np.percentile(v, lo_pct))
    hi = float(np.percentile(v, hi_pct))
    return {
        "quantity": label,
        "unit": unit,
        "median": med,
        "p5": lo,
        "p95": hi,
        "width_pct_of_median": ((hi - lo) / abs(med) * 100.0
                                if med != 0 else np.nan),
        "n": int(v.size),
    }


def summary_table(mc, lo_pct=5.0, hi_pct=95.0):
    """
    Headline numbers: median and 90% interval for final dP, breakthrough
    time and recovery factor, with the interval width as a percentage of
    the median so the three are directly comparable.

    That width column is the point of the whole step — a narrow dP band
    beside a wide recovery band says the fitted parameters reproduce the
    experiment but do not predict it.
    """
    rows = []
    if mc["dp"].size:
        rows.append(_interval_row("Final dP", mc["dp"][:, -1], "mbar",
                                  lo_pct, hi_pct))
    rows.append(_interval_row("Breakthrough time", mc["bt_time"], "min",
                              lo_pct, hi_pct))
    rows.append(_interval_row("Breakthrough PVI", mc["bt_pvi"], "-",
                              lo_pct, hi_pct))
    rows.append(_interval_row("Recovery factor", mc["rf_final"] * 100.0,
                              "% OOIP", lo_pct, hi_pct))
    return pd.DataFrame(rows)


def samples_table(mc):
    """One row per successful sample: its parameters and its outcomes."""
    if not mc["params"]:
        return pd.DataFrame()
    df = pd.DataFrame(mc["params"])
    df["BT_time_min"] = mc["bt_time"]
    df["BT_PVI"] = mc["bt_pvi"]
    df["final_dP_mbar"] = mc["dp"][:, -1]
    df["recovery_pct_OOIP"] = mc["rf_final"] * 100.0
    return df