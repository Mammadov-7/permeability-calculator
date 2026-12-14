"""
Sanity checks on an uploaded ΔP(t) series, run before it is fitted.

A CSV read with the wrong unit selected does not fail: it produces a
series a factor of 10-1000 off, the fit runs, and the fitted parameters
are nonsense with no warning. These checks compare the upload against
what the current inputs say the experiment should look like and suggest
the unit that would make it fit.

Pressure: the single-phase Darcy pressure drop of each phase at its kr
endpoint is ΔP = q μ L / (k kr_max A). The flood starts with only the
displaced phase flowing, so the peak of the record is at least the
displaced phase's endpoint value; and it rarely exceeds the larger of
the two endpoint values by much (the two-phase region and capillary
pressure can push it somewhat above). A peak more than TOLERANCE times
outside [ΔP_displaced, max(ΔP_displaced, ΔP_injected)] points to a unit
error.

Time: the data should end near the simulated total time. An end time
far beyond it, or far short of it, again points to a unit error.

Nothing here changes the data; the page shows the messages as warnings.
"""

import numpy as np

from utils.units import DP_TO_MBAR, TIME_TO_MIN

# Factor outside the expected range that triggers a pressure warning.
# Unit mix-ups are factors of 10 (kPa), 69 (psi), 100 (Pa) and 1000 (bar).
TOLERANCE = 20.0

_MBAR_PER_ATM = 1013.25


def darcy_dp_mbar(q_ml_min, mu_cP, L_cm, k_mD, A_cm2, kr=1.0):
    """Steady single-phase Darcy pressure drop [mbar] in lab units:
    ΔP[atm] = q[cm³/s] μ[cP] L[cm] / (k[D] kr A[cm²])."""
    k_D = k_mD / 1000.0
    return ((q_ml_min / 60.0) * mu_cP * L_cm
            / (k_D * max(kr, 1e-6) * A_cm2)) * _MBAR_PER_ATM


def expected_peak_range_mbar(tp_inputs):
    """(low, high) bounds [mbar] for the peak of the record: the
    displaced phase's endpoint Darcy ΔP (at kr_disp_max), and the larger
    of that and the injected phase's (at kr_inj_max)."""
    core, op = tp_inputs["core"], tp_inputs["operating"]
    params = tp_inputs["kr"]["params"]
    dps = [
        darcy_dp_mbar(op["q_ml_min"], tp_inputs[role]["viscosity_cP"],
                      core["L_cm"], core["k_mD"], core["A_cm2"],
                      kr=params.get(kr_name, 1.0))
        for role, kr_name in (("injected", "kr_inj_max"),
                              ("displaced", "kr_disp_max"))
    ]
    dp_inj, dp_disp = dps
    return dp_disp, max(dp_inj, dp_disp)


def _alternatives(value, unit, table, fits):
    """Other units in `table` under which `value` (already converted with
    `unit`) would satisfy `fits`; returns [(unit, converted_value)]."""
    raw = value / table[unit]
    return [(u, raw * f) for u, f in table.items()
            if u != unit and fits(raw * f)]


def check_uploaded_series(t_min, dp_mbar, tp_inputs, t_unit, dp_unit):
    """
    Plain-text warnings for an uploaded series, or [] when it looks
    consistent with the inputs. t_min and dp_mbar are already converted
    with the units the user selected (t_unit, dp_unit).
    """
    warnings = []
    t_min = np.asarray(t_min, dtype=float)
    dp_mbar = np.asarray(dp_mbar, dtype=float)
    if t_min.size < 2:
        return warnings

    # -- Pressure magnitude -------------------------------------------------
    lo, hi = expected_peak_range_mbar(tp_inputs)
    peak = float(np.max(np.abs(dp_mbar)))
    if peak > 0 and (peak > hi * TOLERANCE or peak < lo / TOLERANCE):
        side = "above" if peak > hi * TOLERANCE else "below"
        expected = (f"{hi:.3g} mbar" if hi <= lo * 1.05
                    else f"{lo:.3g}–{hi:.3g} mbar")
        msg = (f"Pressure check: the data peaks at {peak:.4g} mbar, more "
               f"than {TOLERANCE:.0f}× {side} the {expected} "
               f"expected from Darcy's law for these inputs (each phase "
               f"alone at its kr endpoint). Check the ΔP unit, and the "
               f"core, rate and viscosities on the Two-Phase page.")
        alts = _alternatives(peak, dp_unit, DP_TO_MBAR,
                             lambda v: lo / 3.0 <= v <= hi * 3.0)
        if alts:
            msg += " If the column is in " + " or ".join(
                f"{u} (peak {v:.4g} mbar)" for u, v in alts
            ) + ", it fits — select that unit."
        warnings.append(msg)

    # -- Time span ------------------------------------------------------------
    t_total = float(tp_inputs["operating"]["t_total_min"])
    t_end = float(t_min[-1])
    if t_end > t_total * 1.001:
        msg = (f"Time check: the data runs to {t_end:.4g} min, past the "
               f"Total time of {t_total:.4g} min on the Two-Phase page. "
               f"Points after it are compared with the last simulated "
               f"value, which biases the fit — increase Total time, or "
               f"check the time unit.")
    elif t_end < t_total / TOLERANCE:
        msg = (f"Time check: the data ends at {t_end:.4g} min, under "
               f"1/{TOLERANCE:.0f} of the Total time of {t_total:.4g} min. "
               f"That is possible (a short test), but check the time "
               f"unit.")
    else:
        msg = None
    if msg:
        alts = _alternatives(t_end, t_unit, TIME_TO_MIN,
                             lambda v: t_total / TOLERANCE <= v
                             <= t_total * 1.001)
        if alts:
            msg += " In " + " or ".join(
                f"{u} it would end at {v:.4g} min" for u, v in alts
            ) + "."
        warnings.append(msg)

    return warnings