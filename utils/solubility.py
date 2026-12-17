"""
Gas solubility in water and NaCl brine — Duan-type models.

Pure functions, no Streamlit. Solubility is returned as molality
m_gas [mol gas / kg water].

All models share the Duan–Sun structure: equilibrium between the gas
in the vapour phase and dissolved gas, with the liquid-phase chemical
potential from a T–P correlation and ion interactions from Pitzer
virial terms:

    ln m = ln(y_gas · phi_gas · P) - mu_l0/RT
           - 2 lambda_gas-Na · m_NaCl - zeta_gas-Na-Cl · m_NaCl^2

  CO2:  Duan, Sun, Zhu & Chou (2006), Marine Chemistry 98, 131–139.
        Non-iterative fugacity coefficient (piecewise in T–P), mu/RT,
        lambda and zeta of Duan & Sun (2003). 273–533 K, 0–2000 bar,
        0–4.5 mol/kg. Checked against the experimental data set compiled
        in the open-source CO2REAKT project.
  H2:   Zhu, Cao, Zheng & Chen (2022), Energies 15, 5021. Same Duan–Sun
        structure; H2 fugacity from Peng–Robinson; water vapour from
        the Duan & Mao (2006) water fugacity coefficient. Pure water
        273–423 K, 0–1100 bar; NaCl brine 273–373 K, 0–230 bar,
        0–5 mol/kg. Reproduces the paper's Tables 4–7 within 0.13 %.

Salinity input: mass fraction of NaCl in the brine (e.g. 0.03 for
"3% NaCl") is converted to molality.

Units: T in K, P in bar.
"""

import math

import numpy as np

R = 8.314462618          # J/(mol K)
M_NACL = 58.44277e-3     # kg/mol
M_H2O = 18.01528e-3      # kg/mol

# -- shared helpers -------------------------------------------------------------


def nacl_molality(mass_fraction):
    """mol NaCl per kg water from NaCl mass fraction of the brine."""
    w = float(mass_fraction)
    if w <= 0:
        return 0.0
    return w / ((1.0 - w) * M_NACL)


def water_vapour_pressure_bar(T):
    """Duan & Sun (2003) correlation for the vapour pressure of water."""
    Tc, Pc = 647.29, 220.85
    t = (T - Tc) / Tc
    c1, c2, c3, c4, c5 = (-38.640844, 5.8948420, 59.876516, 26.654627,
                          10.637097)
    return (Pc * T / Tc) * (1 + c1 * (-t) ** 1.9 + c2 * t + c3 * t ** 2
                            + c4 * t ** 3 + c5 * t ** 4)


# -- CO2: Duan et al. (2006) ----------------------------------------------------

_CO2_PHI = {
    # region: (c1 ... c15)
    1: (1.0, 4.7586835e-3, -3.3569963e-6, 0.0, -1.3179396, -3.8389101e-6,
        0.0, 2.2815104e-3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    2: (-7.1734882e-1, 1.5985379e-4, -4.9286471e-7, 0.0, 0.0,
        -2.7855285e-7, 1.1877015e-9, 0.0, 0.0, 0.0, 0.0, -96.539512,
        4.4774938e-1, 101.81078, 5.3783879e-6),
    3: (-6.5129019e-2, -2.1429977e-4, -1.1444930e-6, 0.0, 0.0,
        -1.1558081e-7, 1.1952370e-9, 0.0, 0.0, 0.0, 0.0, -221.34306, 0.0,
        71.820393, 6.6089246e-6),
    4: (5.0383896, -4.4257744e-3, 0.0, 1.9572733, 0.0, 2.4223436e-6, 0.0,
        -9.3796135e-4, -1.5026030, 3.0272240e-3, -31.377342, -12.847063,
        0.0, 0.0, -1.5056648e-5),
    5: (-16.063152, -2.7057990e-3, 0.0, 1.4119239e-1, 0.0, 8.1132965e-7,
        0.0, -1.1453082e-4, 2.3895671, 5.0527457e-4, -17.763460,
        985.92232, 0.0, 0.0, -5.4965256e-7),
    6: (-1.5693490e-1, 4.4621407e-4, -9.1080591e-7, 0.0, 0.0,
        1.0647399e-7, 2.4273357e-10, 0.0, 3.5874255e-1, 6.3319710e-5,
        -249.89661, 0.0, 0.0, 888.76800, -6.6348003e-7),
}


def _co2_saturation_bar(T):
    from CoolProp.CoolProp import PropsSI
    return PropsSI("P", "T", T, "Q", 0, "CO2") / 1e5


def co2_fugacity_coefficient(T, P):
    """Duan et al. (2006) explicit phi_CO2, six T–P regions."""
    if T < 305.0:
        P1 = _co2_saturation_bar(T)
    elif T < 405.0:
        P1 = 75.0 + (T - 305.0) * 1.25
    else:
        P1 = 200.0
    if P < P1:
        reg = 1
    elif T < 340.0:
        reg = 2 if P <= 1000.0 else 3
    elif T < 435.0:
        reg = 4 if P <= 1000.0 else 5
    else:
        reg = 6
    c = _CO2_PHI[reg]
    lnP = math.log(P)
    return (c[0] + (c[1] + c[2] * T + c[3] / T + c[4] / (T - 150.0)) * P
            + (c[5] + c[6] * T + c[7] / T) * P * P
            + (c[8] + c[9] * T + c[10] / T) * lnP
            + (c[11] + c[12] * T) / P + c[13] / T + c[14] * T * T)


def _duan_par(c, T, P):
    """Duan & Sun (2003) parameter form, c1..c10 (zeros allowed)."""
    return (c[0] + c[1] * T + c[2] / T + c[3] * T * T + c[4] / (630.0 - T)
            + c[5] * P + c[6] * P * math.log(T) + c[7] * P / T
            + c[8] * P / (630.0 - T) + c[9] * P * P / (630.0 - T) ** 2)


_CO2_MU = (28.9447706, -0.0354581768, -4770.67077, 1.02782768e-5,
           33.8126098, 9.04037140e-3, -1.14934031e-3, -0.307405726,
           -0.0907301486, 9.32713393e-4)
# lambda: c1 c2 c3 c8 c9 and c11 (T ln P) — c11 handled separately
_CO2_LAMBDA = (-0.411370585, 6.07632013e-4, 97.5347708, 0.0, 0.0, 0.0,
               0.0, -0.0237622469, 0.0170656236, 0.0)
_CO2_LAMBDA_C11 = 1.41335834e-5
_CO2_ZETA = (3.36389723e-4, -1.98298980e-5, 0.0, 0.0, 0.0, 0.0, 0.0,
             2.12220830e-3, -5.24873303e-3, 0.0)


def co2_solubility(T, P, m_nacl=0.0):
    """CO2 molality [mol/kg water], Duan et al. (2006), NaCl brine."""
    Pw = water_vapour_pressure_bar(T)
    y = max((P - Pw) / P, 0.0)
    if y <= 0.0:
        return 0.0
    phi = co2_fugacity_coefficient(T, P)
    mu = _duan_par(_CO2_MU, T, P)
    lam = _duan_par(_CO2_LAMBDA, T, P) + _CO2_LAMBDA_C11 * T * math.log(P)
    zeta = _duan_par(_CO2_ZETA, T, P)
    ln_m = (math.log(y * phi * P) - mu - 2.0 * lam * m_nacl
            - zeta * m_nacl * m_nacl)
    return math.exp(ln_m)


# -- H2: Zhu et al. (2022) ------------------------------------------------------

_H2_MU = (4.18266086e1, -8.24713967e-2, -4.60318630e3, 6.03537635e-5,
          4.12979459e-4, 1.82081207e1, 3.73478602e1, -3.87633253e-1,
          1.34370747e-3, -1.55621990e-6)
_H2_LAMBDA = (-7.68559552e0, 1.91233146e-2, 1.04890475e3, -1.52746819e-5,
              1.59803686e-4, -1.92667249e1, -4.75822792e1, 4.72712503e-1,
              -1.56750050e-3, 1.73272315e-6)
_H2_ZETA = -1.44839161e-2


def _zhu_par(c, T, P):
    """Zhu et al. (2022) Eq. 9."""
    return (c[0] + c[1] * T + c[2] / T + c[3] * T * T + c[4] * P
            + c[5] * P / (T * T) + c[6] / P + c[7] * T / P
            + c[8] * T * T / P + c[9] * T ** 3 / P)


def _pr_fugacity_coefficient(T, P_bar, Tc, Pc_bar, omega):
    """Peng–Robinson fugacity coefficient of a pure gas (vapour root)."""
    Pc = Pc_bar * 1e5
    P = P_bar * 1e5
    kappa = 0.37464 + 1.54226 * omega - 0.26992 * omega * omega
    alpha = (1.0 + kappa * (1.0 - math.sqrt(T / Tc))) ** 2
    a = 0.45724 * R * R * Tc * Tc / Pc * alpha
    b = 0.07780 * R * Tc / Pc
    A = a * P / (R * T) ** 2
    B = b * P / (R * T)
    roots = np.roots([1.0, -(1.0 - B), A - 3 * B * B - 2 * B,
                      -(A * B - B * B - B ** 3)])
    Z = max(r.real for r in roots if abs(r.imag) < 1e-10)
    s2 = math.sqrt(2.0)
    ln_phi = (Z - 1.0 - math.log(Z - B)
              - A / (2 * s2 * B) * math.log((Z + (1 + s2) * B)
                                            / (Z + (1 - s2) * B)))
    return math.exp(ln_phi)


def _water_fugacity_coefficient(T, P):
    """Duan & Mao (2006) phi_H2O, used by Zhu et al. (2022) Eq. 6."""
    a1, a2, a3, a4, a5, a6 = (-1.42006707e-2, 1.08369910e-2,
                              -1.59213160e-6, -1.10804676e-5,
                              -3.14287155, 1.06338095e-3)
    return math.exp(a1 + a2 * P + a3 * P * P + a4 * P * T + a5 * P / T
                    + a6 * P * P / T)


def h2_solubility(T, P, m_nacl=0.0):
    """H2 molality [mol/kg water], Zhu et al. (2022), NaCl brine."""
    Ps = water_vapour_pressure_bar(T)
    if P <= Ps:
        return 0.0
    v_l = 18.0e-6                                   # m^3/mol, liquid water
    y_w = (Ps / (_water_fugacity_coefficient(T, P) * P)
           * math.exp(v_l * (P - Ps) * 1e5 / (R * T)))
    y = max(1.0 - y_w, 0.0)
    if y <= 0.0:
        return 0.0
    # Standard H2 critical constants (NIST); the paper's text rounds them
    # to 33.2 K / 13 bar / -0.216. With these the paper's Tables 4–7 are
    # reproduced to within 0.13 %.
    phi = _pr_fugacity_coefficient(T, P, 33.145, 12.964, -0.219)
    mu = _zhu_par(_H2_MU, T, P)
    lam = _zhu_par(_H2_LAMBDA, T, P)
    ln_m = (math.log(y * phi * P) - mu - 2.0 * lam * m_nacl
            - _H2_ZETA * m_nacl * m_nacl)
    return math.exp(ln_m)


MODELS = {
    "CO2": {"fn": co2_solubility,
            "name": "Duan, Sun, Zhu & Chou (2006)",
            "T_K": (273.0, 533.0), "P_bar": (1.0, 2000.0), "m": (0.0, 4.5)},
    "H2": {"fn": h2_solubility,
           "name": "Zhu, Cao, Zheng & Chen (2022), Duan–Sun type",
           "T_K": (273.15, 423.15), "P_bar": (1.0, 1100.0), "m": (0.0, 5.0)},
}