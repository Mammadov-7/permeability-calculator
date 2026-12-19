"""
Single-phase permeability history matching using Nelder-Mead optimization.

This module solves for the absolute permeability k of a 1D core sample by
matching the simulated steady-state pressure drop to a target value.

The numerical method is a 20-cell finite-difference scheme with implicit
(backward Euler) time stepping, solved each step with a sparse linear
solver (utils.fdm.build_tridiagonal_1d_diffusion).

Compressibility is provided by a pluggable EOS (utils.eos):
    - IncompressibleEOS  → constant c that the caller supplies
    - IdealGasEOS, Peng-Robinson, GERG-2008, CoolProp → c from pressure

Time stepping is adaptive, the way reservoir simulators do it (PFLOTRAN,
MODFLOW, Eclipse's TUNING): the first step is a tenth of the core's
pressure-diffusion time and each later step is a fixed factor larger,
so the early transient is resolved and the late, nearly steady part is
crossed in a few long steps. Backward Euler is unconditionally stable,
so the long steps cost no accuracy at steady state.

Objective function is squared error (SSE) between simulated and target
steady-state ΔP. This matches TwoPhase's objective and enables future
gradient-based optimizers.
"""

import numpy as np
from scipy.sparse.linalg import spsolve
import scipy.optimize

from utils.fdm import build_tridiagonal_1d_diffusion


# ── Physical / numerical constants ──────────────────────────────────────────
N_CELLS  = 20                # spatial cells
MD_TO_M2 = 9.869233e-16      # 1 mD in m²
N_STEPS  = 150               # time steps per run (adaptive schedule)
FIRST_STEP_FRACTION = 0.1    # first step as a fraction of the diffusion time


def diffusion_time_s(k_mD, L_m, mu_Pa_s, phi, c_Pa):
    """
    Characteristic pressure-diffusion time of the core,
    tau = phi * mu * c * L^2 / k  [s].

    A pressure disturbance crosses the core in roughly this time, so the
    transient is over after a few tau. Gas at lab pressure: seconds.
    Liquid: milliseconds.
    """
    k_m2 = max(k_mD, 1e-12) * MD_TO_M2
    return phi * mu_Pa_s * max(c_Pa, 0.0) * L_m * L_m / k_m2


def time_steps_s(total_s, tau_s, n_steps=N_STEPS,
                 first_fraction=FIRST_STEP_FRACTION):
    """
    Geometrically growing step sizes [s] that start at first_fraction *
    tau and add up to exactly total_s in n_steps steps.

    When even uniform steps would be shorter than that first step (a
    slow transient, or a short simulated time), the steps are uniform.
    """
    total_s = float(total_s)
    n = int(n_steps)
    uniform = total_s / n
    dt0 = first_fraction * tau_s
    if not (dt0 > 0.0) or dt0 >= uniform:
        return np.full(n, uniform)

    def _sum(r):                     # sum of dt0 * r**i, i = 0..n-1
        return dt0 * (r ** n - 1.0) / (r - 1.0)

    lo, hi = 1.0 + 1e-12, 2.0
    while _sum(hi) < total_s:        # widen until the bracket holds
        hi *= 2.0
    for _ in range(200):             # bisection on the growth factor
        mid = 0.5 * (lo + hi)
        if _sum(mid) < total_s:
            lo = mid
        else:
            hi = mid
    dts = dt0 * hi ** np.arange(n)
    return dts * (total_s / dts.sum())     # remove the last rounding


def _cell_mean_pressure(P):
    """Representative pressure for compressibility eval (arithmetic mean)."""
    return float(np.mean(P))


def _run_pressure_history(k_mD, N, dx, A, mu, phi, V_b,
                          P_out, q_inj, total_s, dt_fixed_s,
                          eos, T_K, inlet_face=False):
    """
    Solve the 1D compressible-flow system from t = 0 to total_s at
    permeability `k_mD` (in mD).

    Step sizes: uniform dt_fixed_s if given, otherwise the adaptive
    schedule from time_steps_s(), built for this k from the diffusion
    time at the back-pressure (where a gas is most compressible, so the
    transient is longest).

    Compressibility is queried from `eos` once per timestep at the
    mean cell pressure of the previous step. This is a lag-of-one
    linearisation — accurate to first order for our slow pressure
    changes, and avoids nonlinear iteration inside each step.

    Returns (time_min_list, inlet_dp_mbar_list).
    """
    k_m2  = k_mD * MD_TO_M2
    T     = (k_m2 * A) / (mu * dx)
    T_out = (k_m2 * A) / (mu * (dx / 2.0))

    if dt_fixed_s:
        if dt_fixed_s < 0:
            raise ValueError("Fixed step must be positive.")
        n_fixed = int(total_s // dt_fixed_s)
        dts = np.full(n_fixed, dt_fixed_s,dtype=float)
        remaining = total_s - n_fixed * dt_fixed_s
        if remaining > 1e-12*total_s:
            dts = np.append(dts,remaining)
    else:
        tau = diffusion_time_s(k_mD, N * dx, mu, phi,
                               eos.get_compressibility(P_out, T_K))
        dts = time_steps_s(total_s, tau)

    P = np.ones(N) * P_out
    p_out_mbar = P_out / 100.0
    t_list  = []
    dp_list = []
    t_s = 0.0

    for dt in dts:
        # Compressibility from EOS at the previous step's mean pressure.
        c_Pa  = eos.get_compressibility(_cell_mean_pressure(P), T_K)
        C     = (V_b * phi * c_Pa) / dt
        A_mat = build_tridiagonal_1d_diffusion(N, T, T_out, C)

        B = C * P.copy()
        B[0]  += q_inj
        B[-1] += T_out * P_out
        P = spsolve(A_mat, B)

        t_s += dt
        t_list.append(t_s / 60.0)
        # Constant-rate inlet reconstruction. The original observation
        # point is the first cell centre. The outlet already uses dx/2.
        pin = P[0] + (q_inj / (2*T) if inlet_face else 0.0)
        dp_list.append(pin / 100.0 - p_out_mbar)

    return t_list, dp_list


def match_permeability(L_cm, A_cm2, phi, mu_cP, eos, T_K,
                       q_ml_min, P_out_bar,
                       total_time_mins, target_dp_mbar, dt_mins=None, inlet_face=False):
    """
    Run history matching to find the permeability k (in mD) that produces
    a steady-state pressure drop matching `target_dp_mbar`.

    Parameters
    ----------
    L_cm, A_cm2, phi : core geometry
    mu_cP : phase viscosity
    eos : utils.eos.EOS instance
        Provides get_compressibility(P, T) each timestep.
    T_K : float
        Temperature in Kelvin (used by EOS models that need it; ignored
        by IncompressibleEOS and IdealGasEOS but reserved for later PR).
    q_ml_min, P_out_bar : boundary conditions
    total_time_mins : simulated time; the match uses dP at this time
    target_dp_mbar : matching target
    dt_mins : float or None
        None (default): adaptive steps, see time_steps_s(). A number
        gives uniform steps of that size, as before December 2026.

    Returns
    -------
    optimised_k : float [mD]
    time_plot : list[float]  (includes t=0 origin)
    delta_p_plot : list[float]  (includes 0 at t=0)
    n_iterations : int
    """
    # ── Unit conversions (input → SI) ───────────────────────────────────────
    L      = L_cm  / 100.0                    # m
    A      = A_cm2 / 10000.0                  # m²
    mu     = mu_cP * 1e-3                     # Pa·s
    q_inj  = (q_ml_min * 1e-6) / 60.0         # m³/s
    P_out  = P_out_bar * 1e5                  # Pa

    # ── Time / grid setup ──────────────────────────────────────────────────
    total_s    = total_time_mins * 60.0
    dt_fixed_s = dt_mins * 60.0 if dt_mins else None
    dx         = L / N_CELLS
    V_b     = A * dx

    iteration_counter = [0]

    def objective_function(k_array):
        k_guess = k_array[0]
        if k_guess <= 0:
            return 1e12
        _, dp_list = _run_pressure_history(
            k_guess, N_CELLS, dx, A, mu, phi, V_b,
            P_out, q_inj, total_s, dt_fixed_s, eos, T_K, inlet_face,
        )
        # Squared error (matches TwoPhase objective, ready for gradient methods).
        residual = dp_list[-1] - target_dp_mbar
        iteration_counter[0] += 1
        return residual * residual

    # ── Nelder-Mead optimisation ───────────────────────────────────────────
    result = scipy.optimize.minimize(
        objective_function,
        x0=np.array([1500.0]),
        method="Nelder-Mead",
        options={
            "xatol":   1e-4,
            "fatol":   1e-8,   # tighter since we're now squared
            "maxiter": 500,
            "disp":    False,
        },
    )
    if not result.success or result.x[0]<=0 or not np.isfinite(result.fun):
        raise RuntimeError(f"Single-phase match failed: {result.message}")
    optimised_k = result.x[0]

    # ── Final run at the optimised k, for plotting ─────────────────────────
    time_results, dp_results = _run_pressure_history(
        optimised_k, N_CELLS, dx, A, mu, phi, V_b,
        P_out, q_inj, total_s, dt_fixed_s, eos, T_K, inlet_face,
    )
    time_plot    = [0.0] + list(time_results)
    delta_p_plot = [0.0] + list(dp_results)

    return optimised_k, time_plot, delta_p_plot, iteration_counter[0]