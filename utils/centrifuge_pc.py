"""
Capillary pressure from multi-speed centrifuge equilibrium data
(Phase 4, Step 4.2). Drainage measures the positive branch at the
inner face; imbibition (wetting phase drawn in at the outer face,
Pc = 0 at the inner face) the negative, forced-imbibition branch at
the outer face.

At each speed the experiment gives one pair: the capillary pressure at
the inner face,

    Pc1 = 1/2 d_rho w^2 (r2^2 - r1^2)          (exact, from the speed)

and the AVERAGE wetting saturation of the plug, from the produced
volume. The Pc curve needs the LOCAL saturation at the inner face,
S1(Pc1). With Pc = 0 at the outer face, the two are linked by the
Hassler-Brunner integral

    S_avg(Pc1) = (1 + s)/2 * integral_0^1 S(x Pc1) / sqrt(1 - x B) dx,
    s = r1/r2,  B = 1 - s^2

which this module inverts in three standard ways:

  Hassler-Brunner (1945)
      S1 = S_avg + Pc1 dS_avg/dPc1. Exact only for a short core far from
      the axis (s -> 1); otherwise it reads too low.

  Forbes (1994), first solution
      S1 = S_avg + Pc1 dS_avg/dPc1 / (1 + a),  a = (1 - s)/(1 + 2 s).
      The radial correction that makes the formula exact when S is
      linear in Pc over the core. Derived here from the integral above:
      for S = A + C Pc it gives S_avg = A + C Pc1 (2 + s)/(3 (1 + s)).

  Model fit (parameter estimation)
      Choose the Pc model's parameters (and the irreducible saturation)
      so that the integral, evaluated exactly, reproduces every measured
      average saturation. No derivative of noisy data is needed; the
      price is that the answer is confined to the model's shape.

The two closed forms need dS_avg/dPc1 from discrete points. It is taken
as dS_avg/d(ln Pc1) by finite differences, as Pc1 spans decades; points
below the entry pressure (no production) are kept, so the derivative
across the entry is rough, as it is in practice.

Units: Pc in mbar, radii in cm, saturations fractional.
"""

import copy

import numpy as np
from scipy.optimize import least_squares

from utils.centrifuge_solver import equilibrium_profile, inlet_pc_mbar, \
    _pc_inverse, is_imbibition, wet_phase
from utils.pc_models import get_pc_model_class

METHODS = ("Hassler-Brunner", "Forbes")


def experiment_frame(cf_inputs):
    """What changes between drainage and imbibition, in one place."""
    imb = is_imbibition(cf_inputs)
    wet, non = wet_phase(cf_inputs)
    return {
        "process": "imbibition" if imb else "drainage",
        "imb": imb,
        "sw_initial": (cf_inputs["S_inj_r"] if imb
                       else 1.0 - cf_inputs["S_inj_r"]),
        "rho_w": wet["density_kg_m3"], "rho_n": non["density_kg_m3"],
        "face": "outer" if imb else "inner",
        "end": "S_or" if imb else "S_wr",
        "end_html": "S<sub>or</sub>" if imb else "S<sub>wr</sub>",
        "end_long": ("residual non-wetting saturation S_or" if imb
                     else "irreducible wetting saturation S_wr"),
    }


def wetting_saturation(cf_inputs, s_inj):
    """S_w from the injected-phase saturation."""
    return s_inj if is_imbibition(cf_inputs) else 1.0 - s_inj


def forbes_factor(r1_cm, r2_cm, process="drainage"):
    """
    1 / (1 + a) with s = (radius of the face where Pc is measured) /
    (radius of the Pc = 0 face): r1/r2 in drainage, r2/r1 in
    imbibition. Exact when S is linear in Pc over the plug; for
    imbibition it follows from the same integral with the faces
    swapped (S_avg = A + C Pc2 (s + 2) / (3 (s + 1))).
    """
    s = r2_cm / r1_cm if process == "imbibition" else r1_cm / r2_cm
    return (1.0 + 2.0 * s) / (2.0 + s)


def average_to_inlet(pc1_mbar, sw_avg, r1_cm, r2_cm, method,
                     process="drainage"):
    """
    Wetting saturation at the measured face (inner face in drainage,
    outer face in imbibition) from (Pc, average S_w) pairs.
    """
    pc1 = np.asarray(pc1_mbar, dtype=float)
    sw = np.asarray(sw_avg, dtype=float)
    if pc1.size < 2:
        return np.full(pc1.size, np.nan)
    d = np.gradient(sw, np.log(np.abs(pc1)))    # = Pc dS_avg/dPc
    factor = 1.0 if method == "Hassler-Brunner" \
        else forbes_factor(r1_cm, r2_cm, process)
    return np.clip(sw + factor * d, 0.0, 1.0)


def points_from_production(rpm, produced_ml, pv_ml, sw_initial,
                           r1_cm, r2_cm, rho_w, rho_n, process="drainage"):
    """
    (Pc at the measured face, average S_w) from speeds and cumulative
    produced volumes. rho_w / rho_n: wetting / non-wetting densities.
    Drainage produces the wetting phase (S_w falls); imbibition
    produces the non-wetting phase (S_w rises).
    """
    rpm = np.asarray(rpm, dtype=float)
    prod = np.asarray(produced_ml, dtype=float)
    pc1 = np.array([inlet_pc_mbar(r, r1_cm, r2_cm, rho_w, rho_n, process)
                    for r in rpm])
    sign = 1.0 if process == "imbibition" else -1.0
    return pc1, sw_initial + sign * prod / pv_ml


def _with_pc(cf_inputs, model, params, s_wr):
    out = copy.deepcopy(cf_inputs)
    out["pc"] = {"enabled": True, "model": model, "params": dict(params)}
    out["S_disp_r"] = float(s_wr)
    return out


def model_average(cf_inputs, rpm):
    """Average S_w at equilibrium for each speed, from the integral."""
    return np.array([equilibrium_profile(cf_inputs, r, n=801)[2]
                     for r in rpm])


# Skjaeveland's spontaneous-imbibition (positive) branch. A forced-
# imbibition centrifuge only measures the negative branch; the positive
# one comes from a separate spontaneous imbibition test (Amott / USBM),
# so these parameters are held at their input values there.
SPONTANEOUS_PARAMS = ("c_w", "a_w")


def held_pc_params(cf_inputs, model):
    """Pc parameter names the centrifuge data cannot determine."""
    if is_imbibition(cf_inputs) and model == "Skjaeveland":
        return SPONTANEOUS_PARAMS
    return ()


def fit_pc_model(cf_inputs, rpm, sw_avg, model, fit_swr=True):
    """
    Fit the Pc model (and S_wr if fit_swr) to measured average
    saturations through the exact equilibrium integral. Least squares
    in saturation; positive parameters are searched in log space.

    Returns dict: params, S_wr, rmse, sw_model (at the data speeds),
    cf (inputs with the fitted curve), success, message.
    """
    cls = get_pc_model_class(model)
    held = {n: float(cf_inputs["pc"]["params"].get(n, cls.defaults[n])
                     if cf_inputs["pc"]["model"] == model
                     else cls.defaults[n])
            for n in held_pc_params(cf_inputs, model)}
    names = [n for n in cls.parameter_names if n not in held]
    lo = np.array([cls.parameter_bounds[n][0] for n in names], float)
    hi = np.array([cls.parameter_bounds[n][1] for n in names], float)
    logp = lo > 0
    start = np.array([cf_inputs["pc"]["params"].get(n, cls.defaults[n])
                      if cf_inputs["pc"]["model"] == model
                      else cls.defaults[n] for n in names], float)
    sw_avg = np.asarray(sw_avg, dtype=float)
    # The fitted end point is S_disp_r: the irreducible wetting
    # saturation in drainage, the residual non-wetting saturation in
    # imbibition. Either way it must leave room for every measured point.
    room = (1.0 - float(sw_avg.max())) if is_imbibition(cf_inputs) \
        else float(sw_avg.min())
    swr0 = float(np.clip(min(cf_inputs["S_disp_r"], room - 0.01), 0.0, 0.9))

    def unpack(z):
        p = z[:len(names)].copy()
        p[logp] = np.exp(p[logp])
        swr = z[-1] if fit_swr else cf_inputs["S_disp_r"]
        out = dict(zip(names, p))
        out.update(held)
        return {n: out[n] for n in cls.parameter_names}, swr

    z0 = np.where(logp, np.log(np.clip(start, lo, hi)), start)
    zlo = np.where(logp, np.log(lo), lo)
    zhi = np.where(logp, np.log(hi), hi)
    if fit_swr:
        z0 = np.append(z0, min(swr0, room - 1e-3))
        zlo = np.append(zlo, 0.0)
        zhi = np.append(zhi, max(room - 1e-4, 1e-3))
        z0[-1] = np.clip(z0[-1], zlo[-1], zhi[-1])

    def resid(z):
        p, swr = unpack(z)
        return model_average(_with_pc(cf_inputs, model, p, swr), rpm) \
            - sw_avg

    best = None
    for shift in (0.0, -1.0, 1.0):
        zs = z0.copy()
        zs[:len(names)][logp] = np.clip(zs[:len(names)][logp] + shift,
                                        zlo[:len(names)][logp],
                                        zhi[:len(names)][logp])
        try:
            fit = least_squares(resid, zs, bounds=(zlo, zhi),
                                x_scale="jac", max_nfev=400)
        except Exception as e:
            fit = None
            msg = str(e)
        if fit is not None and (best is None or fit.cost < best.cost):
            best = fit
    if best is None:
        return {"success": False, "message": msg}
    p, swr = unpack(best.x)
    cf_fit = _with_pc(cf_inputs, model, p, swr)
    sw_model = model_average(cf_fit, rpm)
    return {"success": bool(best.success), "message": best.message,
            "params": p, "S_wr": float(swr), "held": tuple(held),
            "rmse": float(np.sqrt(np.mean((sw_model - sw_avg) ** 2))),
            "sw_model": sw_model, "cf": cf_fit}


def pc_curve(cf_inputs, n=400):
    """(S_w, Pc [mbar]) of the Pc model in cf_inputs, for plotting."""
    from utils.twophase import make_pc_function
    # Dense near both ends, where Pc climbs or dives steeply.
    e = np.unique(np.concatenate([np.logspace(-4, 0, n // 2),
                                  np.linspace(0.0, 1.0, n // 2)[1:]]))
    if is_imbibition(cf_inputs):
        lo, hi = cf_inputs["S_inj_r"], 1.0 - cf_inputs["S_disp_r"]
        u = np.unique(np.concatenate([e, 1.0 - e])) * 0.9998 + 1e-4
        sw = lo + (hi - lo) * u
        pc = np.asarray(make_pc_function(cf_inputs)(sw), dtype=float)
        return sw, pc
    s_wr = cf_inputs["S_disp_r"]
    sw = s_wr + (1.0 - s_wr) * e
    pc = np.asarray(make_pc_function(cf_inputs)(1.0 - sw), dtype=float)
    return sw, pc


def true_inlet_saturation(cf_inputs, pc1_mbar):
    """S_w at the measured face that the Pc model gives at that Pc."""
    s = _pc_inverse(cf_inputs)(np.asarray(pc1_mbar) * 1e2)
    return s if is_imbibition(cf_inputs) else 1.0 - s