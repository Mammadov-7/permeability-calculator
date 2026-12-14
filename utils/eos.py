"""
Equation of State (EOS) models for fluid compressibility.

Every phase in phases.json declares an `eos_model` field which selects one
of the classes below. The OnePhase solver calls
`eos.get_compressibility(P_Pa, T_K)` once per timestep, at the mean cell
pressure of the previous step (a lag-of-one linearisation), to obtain a
compressibility appropriate for the current pressure and temperature.

Models
------
    incompressible  constant c supplied by the user (liquids)
    ideal_gas       c = 1/P
    peng_robinson   real-gas c from the Peng-Robinson cubic
    gerg2008        GERG-2008 as published (Kunz & Wagner 2012), via
                    pyaga8 — a Rust port of NIST's AGA8 reference code
    coolprop        reference-quality Helmholtz EOS for the pure fluid
                    (e.g. Leachman 2009 for H2, Span-Wagner 1996 for CO2),
                    via CoolProp — what NIST REFPROP uses by default

gerg2008 vs coolprop
--------------------
Both are Helmholtz-energy equations, and for mixtures CoolProp uses the
GERG-2008 mixing framework. The difference is the PURE-fluid equation.
GERG-2008 carries its own shorter pure-fluid equations; REFPROP and
CoolProp default to the more accurate reference equation for each fluid
and offer GERG as published only as an option. For the pure phases in
this tool the two agree within about 0.1% in Z between 0 and 180 C and
1 and 700 bar (checked for H2, CO2, N2, CH4).

Neither changes the matched permeability: OnePhase matches the
steady-state dP, which contains no compressibility term. They buy an
accurate Z, c and density.

Conventions
-----------
All EOS methods take and return SI:
    - Pressure P in Pa
    - Temperature T in K
    - Compressibility c in 1/Pa
    - Density in kg/m3
"""

import math

import numpy as np


R_GAS = 8.314462618          # J/(mol·K)
SQRT2 = math.sqrt(2.0)


class EOS:
    """Abstract base class for EOS models."""

    name = "abstract"

    def get_compressibility(self, P_Pa, T_K):
        """Return isothermal compressibility [1/Pa] at (P, T)."""
        raise NotImplementedError

    def get_z_factor(self, P_Pa, T_K):
        """
        Return the compressibility FACTOR Z = PV/(nRT) [-].

        Not to be confused with get_compressibility, which returns the
        isothermal compressibility c [1/Pa]. Z is dimensionless and equals
        1.0 for an ideal gas.
        """
        return 1.0

    def get_density(self, P_Pa, T_K):
        """
        Return mass density [kg/m3], or None if this EOS has no basis for
        computing one. Nothing in the OnePhase solver consumes density
        (single-phase horizontal flow has no gravity term) — this exists
        for the UI diagnostic and for the Phase 4 centrifuge body force.
        """
        return None

    def root_info(self, P_Pa, T_K):
        """
        Which fluid state the EOS selected at (P, T).

        Every model returns at least the keys
            Z            selected compressibility factor
            two_phase    True if a second, less stable state also solved
                         the EOS at this (P, T) — i.e. the point is close
                         to the vapour-liquid boundary
            phase_guess  "single", "vapour-like" or "liquid-like"
        Real-gas models override this; the default suits models that
        have only one state.
        """
        return {"Z": self.get_z_factor(P_Pa, T_K), "two_phase": False,
                "phase_guess": "single"}

    def describe(self, P_Pa, T_K):
        """Short human-readable summary of this EOS's state at (P, T)."""
        c = self.get_compressibility(P_Pa, T_K)
        return f"{self.name}: c = {c:.3e} /Pa"


class IncompressibleEOS(EOS):
    """
    Constant compressibility — the value the user types in the UI.
    Used for liquids at core-flood conditions where c ~ 4.5e-10 /Pa
    barely changes over the pressure range.
    """

    name = "incompressible"

    def __init__(self, c_Pa=4.5e-10):
        self.c_user = float(c_Pa)

    def get_compressibility(self, P_Pa, T_K):
        return self.c_user


class IdealGasEOS(EOS):
    """
    Ideal-gas isothermal compressibility: c = 1/P.

    Derivation:
        For an ideal gas PV = nRT, at fixed T:
            rho = PM/(RT)  ->  d(rho)/dP = M/(RT) = rho/P
            c = (1/rho)(d(rho)/dP) = 1/P

    Notes
    -----
    - c depends only on local pressure, not temperature (at fixed T).
    - Diverges as P -> 0; the solver should never see P <= 0 because we
      enforce a positive back-pressure.
    - Overestimates c for real gases at high pressure. Use
      PengRobinsonEOS when the Z-factor deviation matters.
    """

    name = "ideal_gas"

    def get_compressibility(self, P_Pa, T_K):
        if P_Pa <= 0.0:
            return 1e-3        # numerical guard, never hit physically
        return 1.0 / P_Pa


class PengRobinsonEOS(EOS):
    """
    Peng-Robinson (1976) real-gas EOS.

        P = RT/(V-b) - a*alpha / (V^2 + 2bV - b^2)

    In compressibility-factor form the cubic is

        Z^3 - (1-B) Z^2 + (A - 3B^2 - 2B) Z - (AB - B^2 - B^3) = 0

    with

        a     = 0.45724 R^2 Tc^2 / Pc
        b     = 0.07780 R Tc / Pc
        kappa = 0.37464 + 1.54226 w - 0.26992 w^2
        alpha = [1 + kappa (1 - sqrt(T/Tc))]^2
        A     = a*alpha*P / (RT)^2
        B     = b*P / (RT)

    Root selection
    --------------
    The cubic has one or three real roots. Roots with Z <= B are
    unphysical (molar volume below the co-volume) and are discarded. If
    two physical roots survive, the one with the lower molar Gibbs energy
    is selected, compared via the fugacity coefficient

        ln(phi) = Z - 1 - ln(Z-B)
                  - A/(2 sqrt(2) B) * ln[(Z+(1+sqrt2)B)/(Z+(1-sqrt2)B)]

    This matches established practice: MRST exposes the same choice as a
    `selectGibbsMinimum` flag, and Gibbs minimisation is the only
    criterion that is both necessary and sufficient for stability. The
    middle root is always thermodynamically unstable and is never chosen.

    Two real physical roots means the operating point sits inside the
    two-phase envelope. `root_info()` reports this so the UI can warn.
    At lab temperature only CO2 (Tc = 304 K) can reach that state; H2,
    N2 and CH4 are supercritical and always give a single root.

    Compressibility
    ---------------
        c = -(1/V)(dV/dP)_T  with  V = ZRT/P
          = 1/P - (1/Z)(dZ/dP)_T

    dZ/dP is evaluated by a central difference with a relative step of
    1e-5 (see `_DP_REL`). Chosen over the analytical derivative for
    verifiability: the finite difference can be checked by hand against
    two Z values printed from the diagnostic readout.

    Accuracy caveat
    ---------------
    Hydrogen has a NEGATIVE acentric factor (w = -0.219). The standard
    kappa correlation above was regressed on hydrocarbons with w roughly
    in [0, 0.5], so PR is extrapolating for H2. At lab temperature
    (Tr ~ 8.8) alpha is near unity and the error is small, but PR is not
    a reference-quality H2 model. For that, use the Muzny-Huber-Kazakov
    (2013) correlation as implemented in NIST REFPROP.
    """

    name = "peng_robinson"

    _DP_REL = 1.0e-5          # relative step for the numerical dZ/dP

    def __init__(self, Tc_K, Pc_Pa, omega, molar_mass_g_mol=None):
        if Tc_K is None or Pc_Pa is None or omega is None:
            raise ValueError(
                "PengRobinsonEOS requires Tc_K, Pc_Pa and omega. "
                "Add them to the phase entry in data/phases.json."
            )
        self.Tc = float(Tc_K)
        self.Pc = float(Pc_Pa)
        self.omega = float(omega)
        self.M = (float(molar_mass_g_mol) / 1000.0
                  if molar_mass_g_mol is not None else None)   # kg/mol

        self.a = 0.45724 * R_GAS ** 2 * self.Tc ** 2 / self.Pc
        self.b = 0.07780 * R_GAS * self.Tc / self.Pc
        self.kappa = (0.37464
                      + 1.54226 * self.omega
                      - 0.26992 * self.omega ** 2)

    # ── Dimensionless groups ───────────────────────────────────────────────
    def _alpha(self, T_K):
        Tr = T_K / self.Tc
        return (1.0 + self.kappa * (1.0 - math.sqrt(Tr))) ** 2

    def _A_B(self, P_Pa, T_K):
        RT = R_GAS * T_K
        A = self.a * self._alpha(T_K) * P_Pa / (RT ** 2)
        B = self.b * P_Pa / RT
        return A, B

    # ── Root selection ─────────────────────────────────────────────────────
    @staticmethod
    def _ln_phi(Z, A, B):
        """Log fugacity coefficient — the Gibbs-energy comparator."""
        if Z <= B:
            return float("inf")
        return (Z - 1.0
                - math.log(Z - B)
                - A / (2.0 * SQRT2 * B)
                * math.log((Z + (1.0 + SQRT2) * B)
                           / (Z + (1.0 - SQRT2) * B)))

    def root_info(self, P_Pa, T_K):
        """
        Solve the cubic and report which root was taken and why.

        Returns dict with keys:
            Z            selected compressibility factor
            n_real       number of real roots of the cubic
            n_physical   number of real roots with Z > B
            two_phase    True if two physical roots existed (inside the
                         two-phase envelope — UI should warn)
            phase_guess  "vapour-like", "liquid-like" or "single"
        """
        A, B = self._A_B(P_Pa, T_K)
        coeffs = [1.0,
                  -(1.0 - B),
                  A - 3.0 * B ** 2 - 2.0 * B,
                  -(A * B - B ** 2 - B ** 3)]
        roots = np.roots(coeffs)
        real = np.sort(roots[np.abs(roots.imag) < 1e-10].real)
        physical = [z for z in real if z > B]

        if not physical:
            # Below the co-volume everywhere — take the largest real root
            # and let the caller see n_physical == 0.
            return {"Z": float(max(real)), "n_real": len(real),
                    "n_physical": 0, "two_phase": False,
                    "phase_guess": "unphysical"}

        if len(physical) == 1:
            return {"Z": float(physical[0]), "n_real": len(real),
                    "n_physical": 1, "two_phase": False,
                    "phase_guess": "single"}

        # Two or three physical roots: smallest is liquid-like, largest is
        # vapour-like, any middle root is unstable and ignored.
        Z_liq, Z_vap = float(physical[0]), float(physical[-1])
        g_liq = self._ln_phi(Z_liq, A, B)
        g_vap = self._ln_phi(Z_vap, A, B)
        if g_liq < g_vap:
            Z, guess = Z_liq, "liquid-like"
        else:
            Z, guess = Z_vap, "vapour-like"
        return {"Z": Z, "n_real": len(real), "n_physical": len(physical),
                "two_phase": True, "phase_guess": guess}

    def get_z_factor(self, P_Pa, T_K):
        return self.root_info(P_Pa, T_K)["Z"]

    # ── Properties ─────────────────────────────────────────────────────────
    def get_compressibility(self, P_Pa, T_K):
        if P_Pa <= 0.0:
            return 1e-3        # numerical guard, matches IdealGasEOS

        h = max(P_Pa * self._DP_REL, 1.0)
        P_lo = max(P_Pa - h, 1.0)
        P_hi = P_Pa + h

        Z = self.get_z_factor(P_Pa, T_K)
        dZdP = ((self.get_z_factor(P_hi, T_K)
                 - self.get_z_factor(P_lo, T_K))
                / (P_hi - P_lo))

        c = 1.0 / P_Pa - dZdP / Z
        # A negative c is unphysical and can only come from a root
        # discontinuity straddling the phase boundary. Fall back to the
        # ideal value rather than handing the solver a bad number.
        return c if c > 0.0 else 1.0 / P_Pa

    def get_density(self, P_Pa, T_K):
        if self.M is None:
            return None
        Z = self.get_z_factor(P_Pa, T_K)
        return P_Pa * self.M / (Z * R_GAS * T_K)

    def describe(self, P_Pa, T_K):
        info = self.root_info(P_Pa, T_K)
        c = self.get_compressibility(P_Pa, T_K)
        c_ideal = 1.0 / P_Pa if P_Pa > 0 else float("nan")
        dev = (c / c_ideal - 1.0) * 100.0
        return (f"peng_robinson: Z = {info['Z']:.4f}, "
                f"c = {c:.3e} /Pa ({dev:+.2f}% vs ideal)")


# ── Optional back-ends ─────────────────────────────────────────────────────
# Imported lazily so the app still starts if either package is missing;
# the UI only offers a model whose package imports.
def _import_pyaga8():
    try:
        import pyaga8
        return pyaga8
    except ImportError:
        return None


def _import_coolprop():
    try:
        import CoolProp.CoolProp as CP
        return CP
    except ImportError:
        return None


def gerg_available():
    return _import_pyaga8() is not None


# The 21 GERG-2008 components, spelled as pyaga8's Composition fields.
# Those fields are write-only, so hasattr() cannot be used to check a name.
GERG_COMPONENTS = (
    "methane", "nitrogen", "carbon_dioxide", "ethane", "propane",
    "isobutane", "n_butane", "isopentane", "n_pentane", "hexane",
    "heptane", "octane", "nonane", "decane", "hydrogen", "oxygen",
    "carbon_monoxide", "water", "hydrogen_sulfide", "helium", "argon",
)


def coolprop_available():
    return _import_coolprop() is not None


class Gerg2008EOS(EOS):
    """
    GERG-2008 (Kunz & Wagner 2012, J. Chem. Eng. Data 57, 3032), as
    published and as standardised in ISO 20765-2 / AGA Report No. 8
    Part 2. Evaluated with pyaga8, Equinor's Python binding to the Rust
    port of NIST's AGA8 code.

    Covers 21 components: methane to decane, N2, CO2, H2, O2, CO, H2O,
    H2S, He, Ar. The phase entry names its component in the
    `gerg_component` field of data/phases.json, using pyaga8's spelling
    (e.g. "hydrogen", "carbon_dioxide").

    Units
    -----
    pyaga8 does NO unit conversion: it takes pressure in kPa and returns
    molar density d in mol/l and dP/dd in kPa/(mol/l). Every call below
    converts at the boundary so the rest of the code sees SI.

    State selection — the part that matters
    ---------------------------------------
    pyaga8 solves for density iteratively from a starting guess. From the
    default ideal-gas start it can converge to a METASTABLE vapour state
    without raising any error: CO2 at 20 C and 60 bar is a liquid
    (Z = 0.1384), but the ideal-gas start returns Z = 0.4467, a factor of
    3.2 out. So every evaluation solves twice — once from the ideal-gas
    density (flag 0) and once from a liquid-like density (flag 2) — and
    keeps the state with the lower molar Gibbs energy. This is the same
    criterion PengRobinsonEOS uses to choose between cubic roots. Over a
    3,040-point grid (H2, CO2, N2, CH4; 0-180 C; 1-700 bar) the selected
    state matched the CoolProp reference equation to within 0.083% in Z.

    Compressibility
    ---------------
    c = (1/rho)(d rho/dP)_T = 1 / (d * dP/dd), from pyaga8's analytical
    dP/dd. Checked against a central difference with relative step 1e-5:
    agreement to five significant figures.
    """

    name = "gerg2008"

    def __init__(self, component, molar_mass_g_mol=None):
        lib = _import_pyaga8()
        if lib is None:
            raise ImportError("gerg2008 needs the pyaga8 package "
                              "(pip install pyaga8).")
        if component not in GERG_COMPONENTS:
            raise ValueError(
                f"'{component}' is not a GERG-2008 component. Set "
                f"`gerg_component` in data/phases.json to one of: "
                f"{', '.join(GERG_COMPONENTS)}.")
        comp = lib.Composition()
        setattr(comp, component, 1.0)
        self._lib = lib
        self._comp = comp
        self.component = component
        self._cache_key = None
        self._cache_val = None

    def _solve(self, P_Pa, T_K, flag):
        g = self._lib.Gerg2008()
        g.set_composition(self._comp)
        g.temperature = float(T_K)
        g.pressure = float(P_Pa) / 1000.0          # Pa -> kPa
        try:
            g.calc_density(flag)
            g.calc_properties()
        except (RuntimeError, ValueError):
            return None
        if not (g.d > 0.0 and math.isfinite(g.z)):
            return None
        return {"d": g.d, "z": g.z, "gibbs": g.g, "dp_dd": g.dp_dd,
                "mm": g.mm}

    def _state(self, P_Pa, T_K):
        key = (float(P_Pa), float(T_K))
        if key == self._cache_key:
            return self._cache_val

        vap = self._solve(P_Pa, T_K, 0)            # ideal-gas start
        liq = self._solve(P_Pa, T_K, 2)            # liquid-like start
        found = [s for s in (vap, liq) if s is not None]
        if not found:
            raise ValueError(
                f"GERG-2008 did not converge for {self.component} at "
                f"{P_Pa / 1e5:.2f} bar, {T_K - 273.15:.2f} C.")

        distinct = (len(found) == 2
                    and abs(vap["d"] - liq["d"]) > 1e-6 * liq["d"])
        best = min(found, key=lambda s: s["gibbs"])
        if distinct:
            guess = "liquid-like" if best is liq else "vapour-like"
        else:
            guess = "single"

        out = {**best, "two_phase": distinct, "phase_guess": guess}
        self._cache_key, self._cache_val = key, out
        return out

    def root_info(self, P_Pa, T_K):
        s = self._state(P_Pa, T_K)
        return {"Z": float(s["z"]), "two_phase": s["two_phase"],
                "phase_guess": s["phase_guess"]}

    def get_z_factor(self, P_Pa, T_K):
        return float(self._state(P_Pa, T_K)["z"])

    def get_compressibility(self, P_Pa, T_K):
        if P_Pa <= 0.0:
            return 1e-3        # numerical guard, matches IdealGasEOS
        s = self._state(P_Pa, T_K)
        # dp_dd in kPa/(mol/l) and d in mol/l give 1/kPa; /1000 -> 1/Pa.
        c = 1.0 / (s["d"] * s["dp_dd"]) / 1000.0
        return c if (c > 0.0 and math.isfinite(c)) else 1.0 / P_Pa

    def get_density(self, P_Pa, T_K):
        s = self._state(P_Pa, T_K)
        return float(s["d"] * s["mm"])     # mol/l * g/mol = g/l = kg/m3

    def describe(self, P_Pa, T_K):
        s = self._state(P_Pa, T_K)
        c = self.get_compressibility(P_Pa, T_K)
        dev = (c * P_Pa - 1.0) * 100.0
        return (f"gerg2008: Z = {s['z']:.4f}, "
                f"c = {c:.3e} /Pa ({dev:+.2f}% vs ideal)")


class CoolPropEOS(EOS):
    """
    Reference-quality Helmholtz equation for the pure fluid, via CoolProp
    (Bell et al. 2014). CoolProp uses the most accurate available equation
    for each fluid — Leachman et al. (2009) for normal hydrogen,
    Span & Wagner (1996) for CO2 — which is also NIST REFPROP's default.
    The phase entry names the fluid in the `coolprop_name` field of
    data/phases.json (e.g. "Hydrogen", "CarbonDioxide").

    For a pure fluid a (P, T) point has a single stable state, and
    CoolProp's PT flash returns it directly, so there is no root choice
    to make. `phase_guess` reports CoolProp's own phase label: liquid and
    supercritical-liquid states count as liquid-like.

    Compressibility comes from CoolProp's analytical isothermal
    compressibility, already in 1/Pa.
    """

    name = "coolprop"

    def __init__(self, fluid):
        CP = _import_coolprop()
        if CP is None:
            raise ImportError("coolprop needs the CoolProp package "
                              "(pip install CoolProp).")
        if not fluid:
            raise ValueError("Set `coolprop_name` in data/phases.json, "
                             "e.g. 'Hydrogen'.")
        try:
            self._AS = CP.AbstractState("HEOS", fluid)
        except ValueError as e:
            raise ValueError(f"CoolProp does not know fluid '{fluid}': {e}")
        self._CP = CP
        self.fluid = fluid
        self._cache_key = None
        self._cache_val = None

    def _state(self, P_Pa, T_K):
        key = (float(P_Pa), float(T_K))
        if key == self._cache_key:
            return self._cache_val
        CP = self._CP
        try:
            self._AS.update(CP.PT_INPUTS, float(P_Pa), float(T_K))
        except ValueError as e:
            raise ValueError(
                f"CoolProp could not evaluate {self.fluid} at "
                f"{P_Pa / 1e5:.2f} bar, {T_K - 273.15:.2f} C: {e}")
        ph = self._AS.phase()
        liquid = ph in (CP.iphase_liquid, CP.iphase_supercritical_liquid)
        out = {
            "z":   self._AS.compressibility_factor(),
            "c":   self._AS.isothermal_compressibility(),
            "rho": self._AS.rhomass(),
            "phase_guess": "liquid-like" if liquid else "single",
        }
        self._cache_key, self._cache_val = key, out
        return out

    def root_info(self, P_Pa, T_K):
        s = self._state(P_Pa, T_K)
        return {"Z": float(s["z"]), "two_phase": False,
                "phase_guess": s["phase_guess"]}

    def get_z_factor(self, P_Pa, T_K):
        return float(self._state(P_Pa, T_K)["z"])

    def get_compressibility(self, P_Pa, T_K):
        if P_Pa <= 0.0:
            return 1e-3        # numerical guard, matches IdealGasEOS
        c = self._state(P_Pa, T_K)["c"]
        return c if (c > 0.0 and math.isfinite(c)) else 1.0 / P_Pa

    def get_density(self, P_Pa, T_K):
        return float(self._state(P_Pa, T_K)["rho"])

    def describe(self, P_Pa, T_K):
        s = self._state(P_Pa, T_K)
        c = self.get_compressibility(P_Pa, T_K)
        dev = (c * P_Pa - 1.0) * 100.0
        return (f"coolprop ({self.fluid}): Z = {s['z']:.4f}, "
                f"c = {c:.3e} /Pa ({dev:+.2f}% vs ideal)")


# ── Reference properties for diagnostics ──────────────────────────────────
def reference_fluid_properties(phase, P_Pa, T_K):
    """
    Reference-equation properties of a pure gas phase at (P, T), from
    CoolProp: viscosity, density, and the critical point. Used only for
    diagnostics in the UI — nothing here feeds the solver.

    Returns None if CoolProp is not installed, the phase has no
    `coolprop_name`, or CoolProp cannot evaluate the state.

    Keys: mu_cP, rho_kg_m3, rho_c_kg_m3, T_c_K, p_c_Pa, state
    """
    CP = _import_coolprop()
    name = phase.get("coolprop_name") if phase else None
    if CP is None or not name or P_Pa <= 0.0 or T_K <= 0.0:
        return None
    try:
        AS = CP.AbstractState("HEOS", name)
        AS.update(CP.PT_INPUTS, float(P_Pa), float(T_K))
        out = {
            "mu_cP":       AS.viscosity() * 1000.0,       # Pa.s -> cP
            "rho_kg_m3":   AS.rhomass(),
            "rho_c_kg_m3": AS.rhomass_critical(),
            "T_c_K":       AS.T_critical(),
            "p_c_Pa":      AS.p_critical(),
        }
    except ValueError:
        return None
    out["state"] = classify_state(out["rho_kg_m3"], P_Pa, T_K,
                                  out["rho_c_kg_m3"], out["T_c_K"],
                                  out["p_c_Pa"])
    return out


def classify_state(rho_kg_m3, P_Pa, T_K, rho_c_kg_m3, T_c_K, p_c_Pa):
    """
    Label a pure-fluid state the way REFPROP and CoolProp do: gas, liquid
    or supercritical — with "dense" added above the critical density,
    where a supercritical fluid behaves like a liquid (CO2 at 60 C and
    200 bar: 724 kg/m3, 1.55 x the critical density).
    """
    dense = rho_kg_m3 > rho_c_kg_m3
    if T_K < T_c_K:
        return "liquid" if dense else "gas"
    if P_Pa >= p_c_Pa:
        return "supercritical (dense)" if dense else "supercritical"
    return "supercritical (dense)" if dense else "gas"


# ── Factory ────────────────────────────────────────────────────────────────
EOS_REGISTRY = {
    "incompressible": IncompressibleEOS,
    "ideal_gas":      IdealGasEOS,
    "peng_robinson":  PengRobinsonEOS,
    "gerg2008":       Gerg2008EOS,
    "coolprop":       CoolPropEOS,
}

# Human-readable labels for UI dropdowns.
EOS_LABELS = {
    "incompressible": "Incompressible — constant c below.",
    "ideal_gas":      "Ideal gas — c = 1/P.",
    "peng_robinson":  "Peng-Robinson — real-gas c from the cubic.",
    "gerg2008":       "GERG-2008 — natural-gas standard (ISO 20765-2).",
    "coolprop":       "Reference EOS (CoolProp) — most accurate pure-fluid "
                      "equation.",
}

# Short names for tables.
EOS_SHORT = {
    "incompressible": "Incompressible",
    "ideal_gas":      "Ideal gas",
    "peng_robinson":  "Peng-Robinson",
    "gerg2008":       "GERG-2008",
    "coolprop":       "Reference (CoolProp)",
}


def has_critical_properties(phase):
    """True if a phase dict carries everything PengRobinsonEOS needs."""
    return all(phase.get(k) is not None
               for k in ("Tc_K", "Pc_Pa", "omega"))


def has_gerg(phase):
    """True if the phase names a GERG component and pyaga8 is installed."""
    return bool(phase.get("gerg_component")) and gerg_available()


def has_coolprop(phase):
    """True if the phase names a CoolProp fluid and CoolProp is installed."""
    return bool(phase.get("coolprop_name")) and coolprop_available()


# ── Component database lookup (custom phases) ──────────────────────────────
# Process simulators (HYSYS, Aspen) take Tc, Pc, omega and molar mass from
# their component database and ask the user to type them only for
# "hypothetical" components outside it. CoolProp's fluid list plays that
# database role here. The GERG-2008 names of the 21 GERG components are
# mapped from their CoolProp names so a looked-up fluid also gets GERG
# when it is one of them.
COOLPROP_TO_GERG = {
    "Methane": "methane", "Nitrogen": "nitrogen",
    "CarbonDioxide": "carbon_dioxide", "Ethane": "ethane",
    "n-Propane": "propane", "IsoButane": "isobutane",
    "n-Butane": "n_butane", "Isopentane": "isopentane",
    "n-Pentane": "n_pentane", "n-Hexane": "hexane",
    "n-Heptane": "heptane", "n-Octane": "octane", "n-Nonane": "nonane",
    "n-Decane": "decane", "Hydrogen": "hydrogen", "Oxygen": "oxygen",
    "CarbonMonoxide": "carbon_monoxide", "Water": "water",
    "HydrogenSulfide": "hydrogen_sulfide", "Helium": "helium",
    "Argon": "argon",
}


def coolprop_fluids():
    """CoolProp's pure-fluid names, sorted case-insensitively; [] when
    CoolProp is not installed."""
    CP = _import_coolprop()
    if CP is None:
        return []
    names = CP.get_global_param_string("FluidsList").split(",")
    return sorted((n for n in names if n), key=str.lower)


def coolprop_constants(name):
    """
    Critical constants of one CoolProp fluid in the units phases.json
    uses, plus the matching GERG-2008 component name (or None).
    Returns None if CoolProp is missing or does not know the fluid.

    Keys: Tc_K, Pc_Pa, omega, molar_mass_g_mol, coolprop_name,
    gerg_component
    """
    CP = _import_coolprop()
    if CP is None or not name:
        return None
    try:
        return {
            "Tc_K": float(CP.PropsSI("Tcrit", name)),
            "Pc_Pa": float(CP.PropsSI("pcrit", name)),
            "omega": float(CP.PropsSI("acentric", name)),
            "molar_mass_g_mol": float(CP.PropsSI("molar_mass", name))
                                * 1000.0,
            "coolprop_name": name,
            "gerg_component": COOLPROP_TO_GERG.get(name),
        }
    except ValueError:
        return None


def available_eos_models(phase):
    """
    The EOS models a phase can use, in dropdown order. Liquids get only
    the constant-c model; gases get ideal gas plus every real-gas model
    the phase has data for.
    """
    if phase.get("eos_model", "incompressible") == "incompressible":
        return ["incompressible"]
    models = ["ideal_gas"]
    if has_critical_properties(phase):
        models.append("peng_robinson")
    if has_gerg(phase):
        models.append("gerg2008")
    if has_coolprop(phase):
        models.append("coolprop")
    return models


def make_eos(eos_model, c_user_Pa=None, phase=None):
    """
    Instantiate an EOS from a model name string.

    Parameters
    ----------
    eos_model : str
        One of the keys in EOS_REGISTRY.
    c_user_Pa : float or None
        User-supplied compressibility, used only by IncompressibleEOS.
    phase : dict or None
        The full phase dict. Required for peng_robinson, which reads
        Tc_K, Pc_Pa, omega and (optionally) molar_mass_g_mol from it;
        for gerg2008, which reads gerg_component; and for coolprop,
        which reads coolprop_name.
    """
    if eos_model not in EOS_REGISTRY:
        raise ValueError(
            f"Unknown eos_model '{eos_model}'. "
            f"Known: {list(EOS_REGISTRY.keys())}"
        )
    cls = EOS_REGISTRY[eos_model]

    if cls is IncompressibleEOS:
        return cls(c_Pa=c_user_Pa if c_user_Pa is not None else 4.5e-10)

    if cls is PengRobinsonEOS:
        if phase is None:
            raise ValueError(
                "peng_robinson needs the phase dict for its critical "
                "properties."
            )
        return cls(
            Tc_K=phase.get("Tc_K"),
            Pc_Pa=phase.get("Pc_Pa"),
            omega=phase.get("omega"),
            molar_mass_g_mol=phase.get("molar_mass_g_mol"),
        )

    if cls is Gerg2008EOS:
        if phase is None:
            raise ValueError("gerg2008 needs the phase dict for its "
                             "gerg_component.")
        return cls(component=phase.get("gerg_component"),
                   molar_mass_g_mol=phase.get("molar_mass_g_mol"))

    if cls is CoolPropEOS:
        if phase is None:
            raise ValueError("coolprop needs the phase dict for its "
                             "coolprop_name.")
        return cls(fluid=phase.get("coolprop_name"))

    return cls()