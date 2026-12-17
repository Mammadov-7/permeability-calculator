"""
Joint history matching of a core flood and a centrifuge experiment
(Phase 4, Step 4.4).

One set of saturation functions (kr of both phases, the Pc curve and
the irreducible wetting saturation S_wr) must reproduce both records:
the pressure drop of the core flood and the produced volume of the
centrifuge. Each experiment constrains what the other cannot:

  - the core flood's pressure drop depends mostly on the injected-phase
    kr and on how the two kr curves combine; on its own its parameters
    trade off along a ridge (Step 3.3);
  - the centrifuge production depends on the displaced-phase kr, Pc and
    S_wr, and barely on a mobile injected phase's kr (Step 4.3).

This is simultaneous matching of several SCAL experiments, as in the
SCA course on numerical history matching (Maas) and the MRST-based SCAL
tool of Montanuniversitaet Leoben.

Objective: the two residual vectors, each divided by its own reading
error, stacked into one least-squares problem, so each experiment
counts in proportion to its information, not its units or number of
points. Optimizer and linearised uncertainty as in centrifuge_fit.

The same function also fits either experiment alone, so the three fits
can be compared on the same data.
"""

import copy
import time

import numpy as np
from scipy.optimize import least_squares

from utils.centrifuge_solver import run_centrifuge, production_at
from utils.centrifuge_fit import parameter_table, get_value, SWR_KEY
from utils.twophase_solver import run_forward, dp_at

MODES = ("Core flood only", "Centrifuge only", "Joint")


def _set(cf, cfd, key, v):
    """Write one parameter into both experiments' inputs."""
    g, n = key
    if g == "kr":
        cf["kr"]["params"][n] = float(v)
        cfd["kr"]["params"][n] = float(v)
    elif g == "pc":
        cf["pc"]["params"][n] = float(v)
        if cfd["pc"].get("enabled") and cfd["pc"]["model"] == \
                cf["pc"]["model"]:
            cfd["pc"]["params"][n] = float(v)
    else:
        cf["S_disp_r"] = float(v)
        cfd["S_disp_r"] = float(v)


def default_free(mode, cf_inputs, cfd_inputs):
    """
    Parameters each fit can resolve:
      core flood only  all kr parameters (Pc off in the flood, S_wr held)
      centrifuge only  displaced-phase kr, Pc, S_wr
      joint            all kr, Pc, S_wr
    """
    table = parameter_table(cf_inputs)
    if mode == "Core flood only":
        keys = [p["key"] for p in table if p["group"] == "kr"]
        if cfd_inputs["pc"].get("enabled"):
            keys += [p["key"] for p in table if p["group"] == "pc"]
        return keys
    if mode == "Centrifuge only":
        return [p["key"] for p in table if p["default_free"]]
    return [p["key"] for p in table]


def fit_experiments(cf_start, cfd_start, free_keys, cf_data=None,
                    cfd_data=None, on_call=None, max_nfev=None):
    """
    cf_data:  (t_h, produced_ml, sigma_ml) or None to leave it out
    cfd_data: (t_min, dp_mbar, sigma_mbar) or None to leave it out
    Sigmas must be given (synthetic) or estimated beforehand.

    Returns dict: params, std, corr, free_keys, chi2_red, per-experiment
    RMS misfit, n_calls, wall_s, message, cf, cfd (fitted inputs).
    """
    table = {p["key"]: p for p in parameter_table(cf_start)}
    free_keys = [tuple(k) for k in free_keys]
    lo = np.array([table[k]["bounds"][0] for k in free_keys])
    hi = np.array([table[k]["bounds"][1] for k in free_keys])
    logm = np.array([table[k]["log"] for k in free_keys])
    to_z = lambda x: np.where(logm, np.log(np.maximum(x, 1e-300)), x)
    to_x = lambda z: np.where(logm, np.exp(z), z)
    x0 = np.clip([get_value(cf_start, k) for k in free_keys], lo, hi)
    z0, zlo, zhi = to_z(x0), to_z(lo), to_z(hi)
    span = zhi - zlo
    z0 = np.clip(z0, zlo + 1e-6 * span, zhi - 1e-6 * span)
    state = {"calls": 0, "best": np.inf}

    def build(z):
        cf, cfd = copy.deepcopy(cf_start), copy.deepcopy(cfd_start)
        for k, v in zip(free_keys, to_x(z)):
            _set(cf, cfd, k, v)
        return cf, cfd

    def parts(z):
        cf, cfd = build(z)
        r_cf = r_cfd = np.empty(0)
        if cf_data is not None:
            t, y, s = cf_data
            try:
                r_cf = (production_at(run_centrifuge(cf), t) - y) / s
            except Exception:
                r_cf = np.full(np.size(t), 1e3)
        if cfd_data is not None:
            t, y, s = cfd_data
            try:
                r_cfd = (dp_at(run_forward(cfd), t) - y) / s
            except Exception:
                r_cfd = np.full(np.size(t), 1e3)
        return r_cf, r_cfd

    def resid(z):
        state["calls"] += 1
        r = np.concatenate(parts(z))
        sse = float(r @ r)
        state["best"] = min(state["best"], sse)
        if on_call is not None:
            on_call(state["calls"], sse, state["best"])
        return r

    t0 = time.perf_counter()
    fit = least_squares(resid, z0, bounds=(zlo, zhi), x_scale="jac",
                        diff_step=1e-3,
                        max_nfev=max_nfev or 40 * (len(free_keys) + 1))
    wall = time.perf_counter() - t0

    x = to_x(fit.x)
    r_cf, r_cfd = parts(fit.x)
    r = np.concatenate([r_cf, r_cfd])
    n, m = r.size, len(free_keys)
    chi2_red = float(r @ r) / max(n - m, 1)
    try:
        cov_z = np.linalg.pinv(fit.jac.T @ fit.jac)
        sd_z = np.sqrt(np.maximum(np.diag(cov_z), 0.0))
        d = np.where(sd_z > 0, sd_z, 1.0)
        corr = cov_z / np.outer(d, d)
        sd_x = np.where(logm, x * sd_z, sd_z)
    except np.linalg.LinAlgError:
        sd_x, corr = np.full(m, np.nan), np.full((m, m), np.nan)

    cf_fit, cfd_fit = build(fit.x)
    return {
        "params": dict(zip(free_keys, x)), "std": dict(zip(free_keys, sd_x)),
        "corr": corr, "free_keys": free_keys, "chi2_red": chi2_red,
        "rms_cf_ml": (float(np.sqrt(np.mean((r_cf * cf_data[2]) ** 2)))
                      if cf_data is not None else None),
        "rms_cfd_mbar": (float(np.sqrt(np.mean((r_cfd * cfd_data[2]) ** 2)))
                         if cfd_data is not None else None),
        "n_calls": state["calls"], "wall_s": wall,
        "message": str(fit.message), "cf": cf_fit, "cfd": cfd_fit,
    }