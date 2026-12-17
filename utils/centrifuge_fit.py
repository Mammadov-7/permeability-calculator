"""
History matching of a multi-speed centrifuge experiment (Phase 4,
Step 4.3): fit the produced volume against time, all speeds at once.

Workflow, as in the centrifuge literature (Bauget, Gautier, Lenormand &
Samouillet, SCA2012-13, Cydarex/IFPEN):
  1. Pc and the irreducible saturation are first estimated from the
     end-of-step volumes (Step 4.2's equilibrium fit, the analogue of
     their Forbes first guess).
  2. The displaced-phase kr is then fitted to the production transient,
     with Pc refined at the same time.
The injected-phase kr is fixed by default: when the injected phase is
far more mobile (gas), production barely depends on it.

Optimizer: Levenberg-Marquardt-type trust region (SciPy least_squares,
bounded), which Step 3.1 found ~20x cheaper than DE from a reasonable
start. Residuals are (simulated - measured) / sigma, so chi^2_red ~ 1
means the misfit equals the reading error.

Linearised uncertainty: cov = (J^T J)^-1 at the optimum (scaled by
chi^2_red when sigma is estimated), the standard output of
least-squares history-matching tools. It describes the curvature at the
best fit, not the full non-uniqueness; the MCMC of Step 3.3 does that.
"""

import copy
import time

import numpy as np
from scipy.optimize import least_squares

from utils.centrifuge_solver import run_centrifuge, production_at
from utils.centrifuge_pc import fit_pc_model, points_from_production
from utils.kr_models import get_model_class
from utils.pc_models import get_pc_model_class

SWR_KEY = ("swr", "S_disp_r")


def parameter_table(cf_inputs):
    """
    Every fittable parameter: list of dicts with key, label, bounds,
    log (search in log space), group, default_free.
    """
    out = []
    kcls = get_model_class(cf_inputs["kr"]["model"])
    disp_names = set(getattr(kcls, "displaced_param_names", []))
    for n in kcls.parameter_names:
        lo, hi = kcls.parameter_bounds[n]
        out.append({"key": ("kr", n), "label": f"kr: {n}",
                    "bounds": (float(lo), float(hi)),
                    "log": bool(kcls.log_space_params.get(n, False)),
                    "group": "kr", "default_free": n in disp_names})
    pcls = get_pc_model_class(cf_inputs["pc"]["model"])
    for n in pcls.parameter_names:
        lo, hi = pcls.parameter_bounds[n]
        cfg = pcls.param_display.get(n, {})
        out.append({"key": ("pc", n),
                    "label": f"Pc: {cfg.get('label', n)}",
                    "bounds": (float(lo), float(hi)),
                    "log": float(lo) > 0, "group": "pc",
                    "default_free": True})
    out.append({"key": SWR_KEY, "label": "S_wr (irreducible wetting)",
                "bounds": (0.0, 0.6), "log": False, "group": "swr",
                "default_free": True})
    return out


def get_value(cf, key):
    g, n = key
    if g == "kr":
        return float(cf["kr"]["params"][n])
    if g == "pc":
        return float(cf["pc"]["params"][n])
    return float(cf["S_disp_r"])


def set_value(cf, key, v):
    g, n = key
    if g == "kr":
        cf["kr"]["params"][n] = float(v)
    elif g == "pc":
        cf["pc"]["params"][n] = float(v)
    else:
        cf["S_disp_r"] = float(v)


def synthetic_measurements(res, interval_min, noise_ml, seed=0):
    """Camera readings every interval_min with Gaussian reading error."""
    t_end = float(res["t_h"][-1])
    t = np.arange(interval_min, t_end * 60.0 + 1e-9, interval_min) / 60.0
    prod = production_at(res, t)
    if noise_ml > 0:
        prod = prod + np.random.default_rng(seed).normal(0, noise_ml,
                                                         t.size)
    return t, prod


def end_of_step_volumes(schedule, t_h, prod_ml):
    """Measured volume at the end of each speed step (interpolated)."""
    t_end = np.cumsum([s["hours"] for s in schedule])
    return np.array([s["rpm"] for s in schedule]), \
        np.interp(t_end, t_h, prod_ml)


def equilibrium_start(cf_inputs, schedule, t_h, prod_ml, pv_ml,
                      fit_swr=True):
    """Pc parameters and S_wr from the end-of-step volumes (Step 4.2)."""
    rpm, v_end = end_of_step_volumes(schedule, t_h, prod_ml)
    core, rotor = cf_inputs["core"], cf_inputs["rotor"]
    r2 = rotor["r_outer_cm"]
    r1 = r2 - core["L_cm"]
    _, sw_avg = points_from_production(
        rpm, v_end, pv_ml, 1.0 - cf_inputs["S_inj_r"], r1, r2,
        cf_inputs["displaced"]["density_kg_m3"],
        cf_inputs["injected"]["density_kg_m3"])
    return fit_pc_model(cf_inputs, rpm, sw_avg, cf_inputs["pc"]["model"],
                        fit_swr=fit_swr)


def fit_production(cf_start, t_h, prod_ml, free_keys, sigma_ml=None,
                   max_nfev=None, on_call=None):
    """
    Fit the free parameters to measured production.

    sigma_ml: reading error. If None it is estimated from the misfit
    (chi^2_red = 1), and the uncertainties are scaled accordingly.

    Returns dict: cf (fitted inputs), params {key: value}, std {key: 1
    sigma}, corr (matrix in free_keys order), rmse_ml, chi2_red,
    n_calls, wall_s, success, message, res (final simulation).
    """
    table = {p["key"]: p for p in parameter_table(cf_start)}
    free_keys = [tuple(k) for k in free_keys]
    t_h = np.asarray(t_h, float)
    prod_ml = np.asarray(prod_ml, float)
    sig = float(sigma_ml) if sigma_ml else 1.0

    lo = np.array([table[k]["bounds"][0] for k in free_keys])
    hi = np.array([table[k]["bounds"][1] for k in free_keys])
    logm = np.array([table[k]["log"] for k in free_keys])
    x0 = np.clip([get_value(cf_start, k) for k in free_keys], lo, hi)
    to_z = lambda x: np.where(logm, np.log(np.maximum(x, 1e-300)), x)
    to_x = lambda z: np.where(logm, np.exp(z), z)
    z0, zlo, zhi = to_z(x0), to_z(lo), to_z(hi)
    # least_squares needs the start strictly inside the bounds
    span = zhi - zlo
    z0 = np.clip(z0, zlo + 1e-6 * span, zhi - 1e-6 * span)

    state = {"calls": 0, "best": np.inf}

    def build(z):
        cf = copy.deepcopy(cf_start)
        for k, v in zip(free_keys, to_x(z)):
            set_value(cf, k, v)
        return cf

    def resid(z):
        state["calls"] += 1
        try:
            sim = production_at(run_centrifuge(build(z)), t_h)
            r = (sim - prod_ml) / sig
        except Exception:
            r = np.full(t_h.size, 1e3)
        sse = float(np.sum(r * r))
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
    cf_fit = build(fit.x)
    res = run_centrifuge(cf_fit)
    sim = production_at(res, t_h)
    n, m = t_h.size, len(free_keys)
    chi2 = float(np.sum(((sim - prod_ml) / sig) ** 2))
    chi2_red = chi2 / max(n - m, 1)

    J = fit.jac
    try:
        cov_z = np.linalg.pinv(J.T @ J)
        if not sigma_ml:
            cov_z = cov_z * chi2_red
        sd_z = np.sqrt(np.maximum(np.diag(cov_z), 0.0))
        corr = cov_z / np.outer(np.where(sd_z > 0, sd_z, 1.0),
                                np.where(sd_z > 0, sd_z, 1.0))
        sd_x = np.where(logm, x * sd_z, sd_z)
    except np.linalg.LinAlgError:
        sd_x = np.full(m, np.nan)
        corr = np.full((m, m), np.nan)

    return {
        "cf": cf_fit, "res": res, "sim_at_data": sim,
        "params": dict(zip(free_keys, x)),
        "std": dict(zip(free_keys, sd_x)),
        "corr": corr, "free_keys": free_keys,
        "rmse_ml": float(np.sqrt(np.mean((sim - prod_ml) ** 2))),
        "chi2_red": chi2_red, "sigma_given": bool(sigma_ml),
        "n_calls": state["calls"], "wall_s": wall,
        "success": bool(fit.success), "message": str(fit.message),
    }