"""
Fluid state and viscosity check for the Two-Phase page.

The IMPES solver treats both phases as incompressible with the constant
density and viscosity from the phase library, and never calls an EOS.
What it does depend on is each phase's viscosity, through the mobility
kr / μ. A fit therefore returns kr / μ, not kr: if the viscosity in use
is off from the true value by a factor f = μ_true / μ_used, the fitted
kr endpoint of that phase is off by the same factor (the kr–μ
degeneracy), and every forward prediction uses the wrong mobility.

This module evaluates each phase at the back-pressure and temperature
with the reference equation (CoolProp, via utils.eos) and reports its
state and how far the library viscosity is from the reference one. It
is the same check the OnePhase page runs after a match, with the same
10% threshold. Phases without a CoolProp name get their library type
and no check.
"""

from utils.eos import reference_fluid_properties

# Same threshold as the OnePhase page (app.py, VISCOSITY_WARN_FRAC).
VISCOSITY_WARN_FRAC = 0.10

# kr endpoint parameter of each role (Corey and LET share these names).
_KR_ENDPOINT = {"injected": "kr_inj_max", "displaced": "kr_disp_max"}


def fluid_check(phases, P_Pa, T_K):
    """
    phases : list of (role, phase dict) with role "injected"/"displaced"
    P_Pa, T_K : conditions to evaluate at (back-pressure, temperature)

    Returns (rows, warnings): rows for a table, one per phase, and a
    plain-text warning for each phase whose library viscosity is more
    than VISCOSITY_WARN_FRAC off the reference value.
    """
    rows, warnings = [], []
    for role, ph in phases:
        ref = reference_fluid_properties(ph, P_Pa, T_K)
        mu_used = float(ph["viscosity_cP"])
        if ref is None:
            rows.append({
                "Role": role, "Phase": ph["name"],
                "State": f"{ph['type']} (library)",
                "μ in use [cP]": f"{mu_used:.4g}",
                "μ reference [cP]": "—", "Ratio": "—",
            })
            continue
        ratio = ref["mu_cP"] / mu_used if mu_used > 0 else float("nan")
        rows.append({
            "Role": role, "Phase": ph["name"], "State": ref["state"],
            "μ in use [cP]": f"{mu_used:.4g}",
            "μ reference [cP]": f"{ref['mu_cP']:.4g}",
            "Ratio": f"{ratio:.2f}×",
        })
        if mu_used > 0 and abs(ratio - 1.0) > VISCOSITY_WARN_FRAC:
            kr_name = _KR_ENDPOINT.get(role, "kr_max")
            warnings.append(
                f"Viscosity check — {ph['name']} ({role} phase): at "
                f"{P_Pa / 1e5:.2f} bar and {T_K - 273.15:.2f} °C it is "
                f"{ref['state']} with a reference viscosity of "
                f"{ref['mu_cP']:.4g} cP, but {mu_used:.4g} cP is in use "
                f"({ratio:.2f}×). The simulator sees viscosity only "
                f"through kr / μ, so a fitted {kr_name} is the true value "
                f"divided by {ratio:.2f} (multiply it by {ratio:.2f} to "
                f"correct it), and forward runs use the wrong mobility "
                f"for this phase. Enter "
                f"{ref['mu_cP']:.4g} cP in its Viscosity field."
            )
    return rows, warnings