"""
1D IMPES simulator for a multi-speed drainage centrifuge experiment.

Pure NumPy. No Streamlit.

The experiment
--------------
A core plug spins about an axis. Its inner face sits at radius r1, its
outer face at r2 = r1 + L. The plug starts saturated with the denser,
wetting phase (brine, water). The lighter, non-wetting phase (gas, oil)
surrounds the inner face. Spinning pushes the dense phase out through
the outer face and draws the light phase in through the inner face.
At each speed the flow slows until capillary and centrifugal forces
balance; the speed is then raised. The measured data are the produced
volume of the dense phase against time (camera readings) and, from
the end of each step, the equilibrium average saturation.

Model (two ends open, Hassler-Brunner outlet)
---------------------------------------------
Same formulation as Andersen et al. (published model validated against
the commercial simulator SENDRA), with x the radius:

    u_i  = -lambda_i (dp_i/dr - rho_i w^2 r),   lambda_i = k kr_i / mu_i
    phi dS_i/dt = -du_i/dr,   S_w + S_n = 1,   Pc = p_n - p_w

Total velocity u_T = u_w + u_n is uniform along the core (1D,
incompressible). The non-wetting (injected) flux is

    u_n = f_n u_T - M (dPc/dr + d_rho w^2 r),   M = lambda_w lambda_n / lambda_T

with d_rho = rho_w - rho_n > 0, so spinning drives the wetting phase
outward relative to the non-wetting phase.

Boundary conditions:
    inner face r1: only the non-wetting phase enters (lambda_w = 0
                   there); its pressure is the hydrostatic pressure of
                   the surrounding non-wetting fluid,
                   p_n(r1) = -1/2 rho_n w^2 (r2^2 - r1^2)
    outer face r2: p_w = p_n = 0, so Pc = 0 (Hassler-Brunner); only the
                   wetting phase leaves (lambda_n = 0 there)

u_T follows from integrating dp_w/dr from r1 to r2 and imposing
p_w(r2) = 0. It is linear in u_T, so one division per step. Backflow
(u_T < 0) is allowed but in practice only appears as a tiny
correction near equilibrium; below the entry pressure nothing moves.

At equilibrium every flux is zero and Pc(r) = 1/2 d_rho w^2 (r2^2 - r^2),
which depends only on the Pc curve, not on kr or viscosities. That is
the check this module offers (equilibrium_profile).

Discretisation: cell-centred finite volume, N cells; viscous part of
the non-wetting flux upwinded by u_T (outward), capillary-gravity part
by hybrid upwinding (each phase's mobility from the cell it leaves).
Fully implicit in time (backward Euler, Newton with a finite-
difference Jacobian; N is small, so one batched evaluation gives it).
Speed changes are instantaneous (no ramp).

Units in: cm, mD, cP, kg/m^3, rpm, hours, mbar (Pc model output).
Units out: cm, hours, ml, mbar, fractional saturation.
"""

import numpy as np

from utils.twophase import make_kr_functions, make_pc_function

CM_TO_M = 1e-2
MD_TO_M2 = 9.869233e-16
CP_TO_PA_S = 1e-3
MBAR_TO_PA = 1e2
PA_TO_MBAR = 1e-2
H_TO_S = 3600.0


def rpm_to_rad_s(rpm):
    return 2.0 * np.pi * float(rpm) / 60.0


def inlet_pc_mbar(rpm, r1_cm, r2_cm, rho_w, rho_n, process="drainage"):
    """
    Equilibrium capillary pressure at the face where it is measured
    [mbar]: the inner face in drainage (+1/2 d_rho w^2 (r2^2 - r1^2)),
    the outer face in imbibition (the same magnitude, negative).
    """
    w = rpm_to_rad_s(rpm)
    r1, r2 = r1_cm * CM_TO_M, r2_cm * CM_TO_M
    pc = 0.5 * (rho_w - rho_n) * w * w * (r2 * r2 - r1 * r1) * PA_TO_MBAR
    return -pc if process == "imbibition" else pc


def is_imbibition(cf_inputs):
    return cf_inputs.get("process_type", "drainage") == "imbibition"


def wet_phase(cf_inputs):
    """(wetting phase dict, non-wetting phase dict)."""
    if is_imbibition(cf_inputs):
        return cf_inputs["injected"], cf_inputs["displaced"]
    return cf_inputs["displaced"], cf_inputs["injected"]


def _pc_inverse(cf_inputs):
    """
    S_inj as a function of Pc [Pa], from a fine table.
    Drainage: Pc rises with S_inj; below the smallest Pc (the entry
    pressure for Brooks-Corey) the core stays at the initial saturation.
    Imbibition: Pc falls as the wetting phase (S_inj) comes in; above
    the table's largest Pc nothing has entered yet, below its smallest
    the core is at the end-point saturation.
    """
    s_ir, s_dr = cf_inputs["S_inj_r"], cf_inputs["S_disp_r"]
    pc_mbar = make_pc_function(cf_inputs)
    S = np.linspace(s_ir, 1.0 - s_dr, 4001)
    pc = np.asarray(pc_mbar(S), dtype=float) * MBAR_TO_PA
    if is_imbibition(cf_inputs):
        pc_dec = np.minimum.accumulate(pc)           # non-increasing

        def inv(p):
            return np.interp(p, pc_dec[::-1], S[::-1], left=1.0 - s_dr,
                             right=s_ir)
        return inv
    pc = np.maximum.accumulate(pc)

    def inv(p):
        return np.interp(p, pc, S, left=s_ir, right=1.0 - s_dr)

    return inv


def equilibrium_profile(cf_inputs, rpm, n=2001):
    """
    Analytical equilibrium at one speed: r [cm], S_w(r) and the average
    wetting saturation, from
        drainage:    Pc(r) =  1/2 d_rho w^2 (r2^2 - r^2)   (Pc=0 at r2)
        imbibition:  Pc(r) = -1/2 d_rho w^2 (r^2 - r1^2)   (Pc=0 at r1)
    """
    core, rotor = cf_inputs["core"], cf_inputs["rotor"]
    r2 = rotor["r_outer_cm"] * CM_TO_M
    r1 = r2 - core["L_cm"] * CM_TO_M
    wet, non = wet_phase(cf_inputs)
    d_rho = wet["density_kg_m3"] - non["density_kg_m3"]
    w = rpm_to_rad_s(rpm)
    r = np.linspace(r1, r2, n)
    if is_imbibition(cf_inputs):
        pc = -0.5 * d_rho * w * w * (r * r - r1 * r1)
        s_w = _pc_inverse(cf_inputs)(pc)
    else:
        pc = 0.5 * d_rho * w * w * (r2 * r2 - r * r)
        s_w = 1.0 - _pc_inverse(cf_inputs)(pc)
    return r / CM_TO_M, s_w, float(np.trapezoid(s_w, r) / (r2 - r1))


def check_inputs(cf_inputs):
    """Return a list of problems that stop a centrifuge run."""
    msgs = []
    inj, dis = cf_inputs["injected"], cf_inputs["displaced"]
    if is_imbibition(cf_inputs):
        if not inj["density_kg_m3"] > dis["density_kg_m3"]:
            msgs.append(
                f"In imbibition the injected wetting phase "
                f"({inj['name']}, {inj['density_kg_m3']:g} kg/m³) must be "
                f"denser than the displaced phase ({dis['name']}, "
                f"{dis['density_kg_m3']:g} kg/m³), so spinning drives it "
                f"in through the outer face.")
    elif not dis["density_kg_m3"] > inj["density_kg_m3"]:
        msgs.append(
            f"The displaced phase ({dis['name']}, "
            f"{dis['density_kg_m3']:g} kg/m³) must be denser than the "
            f"injected phase ({inj['name']}, {inj['density_kg_m3']:g} "
            f"kg/m³); otherwise spinning does not push it out.")
    if not cf_inputs["pc"]["enabled"]:
        msgs.append("Capillary pressure is off. A centrifuge experiment "
                    "measures capillary pressure, so a Pc model is needed.")
    L = cf_inputs["core"]["L_cm"]
    r2 = cf_inputs["rotor"]["r_outer_cm"]
    if not r2 > L:
        msgs.append(f"The outer radius ({r2:g} cm) must be larger than "
                    f"the core length ({L:g} cm).")
    sched = cf_inputs["schedule"]
    if not sched:
        msgs.append("The speed schedule is empty.")
    for i, s in enumerate(sched, start=1):
        if not (s["rpm"] > 0 and s["hours"] > 0):
            msgs.append(f"Step {i}: speed and duration must be positive.")
    return msgs


def run_centrifuge(cf_inputs, n_profiles_per_step=6, dt_first_s=1.0,
                   dS_target=0.02, max_iter=12, max_steps=200_000,
                   cnv_tol=1e-5, mb_tol=1e-9):
    """
    Simulate the whole speed schedule with a fully implicit (backward
    Euler) scheme and Newton's method, as the published centrifuge
    models and the commercial SCAL simulators do. An explicit scheme is
    held to time steps of a fraction of a second by the capillary and
    centrifugal terms, while one speed step lasts hours.

    Time step: restarts at dt_first_s after each speed change, then
    grows so the largest saturation change per step stays near
    dS_target (at most doubling); halves when Newton fails.

    Returns dict with:
        t_h, prod_ml, Sw_avg, rpm_t     record at every time step
        steps   list per speed: rpm, hours, t_end_h, pc_inlet_mbar,
                Sw_avg_sim, Sw_avg_eq, prod_sim_ml, prod_eq_ml
        r_cm, profiles_t_h, profiles_Sw (n, N) saturation profiles
        PV_ml, n_steps, n_newton, mass_balance_ml (outlet-flux integral
        minus produced volume from saturations; ~0 when volume is
        conserved)
    """
    problems = check_inputs(cf_inputs)
    if problems:
        raise ValueError(" ".join(problems))

    core, rotor = cf_inputs["core"], cf_inputs["rotor"]
    L = core["L_cm"] * CM_TO_M
    A = core["A_cm2"] * CM_TO_M * CM_TO_M
    phi = core["phi"]
    k = core["k_mD"] * MD_TO_M2
    r2 = rotor["r_outer_cm"] * CM_TO_M
    r1 = r2 - L
    N = int(cf_inputs["numerical"]["N_cells"])
    dx = L / N
    rc = r1 + (np.arange(N) + 0.5) * dx          # cell centres
    rf = r1 + (np.arange(1, N)) * dx             # interior faces
    PV = phi * A * L

    imb = is_imbibition(cf_inputs)
    wet, non = wet_phase(cf_inputs)
    mu_n = non["viscosity_cP"] * CP_TO_PA_S
    mu_w = wet["viscosity_cP"] * CP_TO_PA_S
    rho_n = non["density_kg_m3"]
    rho_w = wet["density_kg_m3"]
    d_rho = rho_w - rho_n

    s_ir, s_max = cf_inputs["S_inj_r"], 1.0 - cf_inputs["S_disp_r"]
    kr_inj_fn, kr_dis_fn = make_kr_functions(cf_inputs)
    # wetting / non-wetting kr as functions of S_inj
    kr_n_fn, kr_w_fn = ((kr_dis_fn, kr_inj_fn) if imb
                        else (kr_inj_fn, kr_dis_fn))
    pc_raw = make_pc_function(cf_inputs)
    # A Pc model that climbs towards infinity at an end point (Brooks-
    # Corey near S_wr, Skjaeveland's spontaneous branch near S_wr) makes
    # the Newton iteration fail when the core starts at that end point.
    # Pc beyond ten times the largest centrifugal Pc of the schedule
    # changes neither the equilibrium nor the measured branch, so it is
    # capped there, the way tabulated Pc in reservoir simulators is
    # finite at its end points.
    _w_max = max(float(s["rpm"]) for s in cf_inputs["schedule"]) \
        * 2.0 * np.pi / 60.0
    pc_cap = max(10.0 * abs(d_rho) * 0.5 * _w_max ** 2 * (r2 * r2 - r1 * r1)
                 / MBAR_TO_PA, 1000.0)

    def pc_mbar(S):
        return np.clip(np.asarray(pc_raw(S), dtype=float), -pc_cap, pc_cap)

    # mobility of the injected phase entering from its reservoir
    mu_inj = mu_w if imb else mu_n
    lam_in = float(k * kr_inj_fn(np.array([s_max]))[0] / mu_inj)
    lam_n_in = lam_in

    def fluxes(Sm, w2):
        """
        Non-wetting fluxes at the N+1 faces and u_T, for a batch of
        saturation vectors Sm (m, N).

        Viscous part upwinded by u_T (always outward); capillary-gravity
        part by hybrid upwinding (Lee, Efendiev & Tchelepi 2015): the
        non-wetting mobility comes from the cell it flows out of, the
        wetting mobility likewise, so no phase leaves a cell that has
        none of it.
        """
        ln = k * kr_n_fn(Sm) / mu_n
        lw = k * kr_w_fn(Sm) / mu_w
        lt = ln + lw
        pc = np.asarray(pc_mbar(Sm), dtype=float) * MBAR_TO_PA
        ln_fc = 0.5 * (ln[:, :-1] + ln[:, 1:])
        lw_fc = 0.5 * (lw[:, :-1] + lw[:, 1:])
        lt_fc = np.maximum(ln_fc + lw_fc, 1e-300)
        p_n_r1 = -0.5 * rho_n * w2 * (r2 * r2 - r1 * r1)
        C0 = (p_n_r1 + 0.5 * rho_n * w2 * (rc[0] ** 2 - r1 * r1)
              - pc[:, 0]
              + np.sum((-ln_fc * (pc[:, 1:] - pc[:, :-1])
                        + dx * (ln_fc * rho_n + lw_fc * rho_w) * w2 * rf)
                       / lt_fc, axis=1)
              + 0.5 * rho_w * w2 * (r2 * r2 - rc[-1] ** 2))
        lw_out = lw[:, -1]
        B = (0.5 * dx / lam_n_in + np.sum(dx / lt_fc, axis=1)
             + 0.5 * dx / np.maximum(lw_out, 1e-300))
        # u_T may go slightly negative near equilibrium (water drawn
        # back in at the outer face, non-wetting phase leaving at the
        # inner face). Clamping it at zero puts a kink exactly where
        # Newton works hardest.
        u_T = np.where(lw_out > 0.0, C0 / B, 0.0)
        back = u_T < 0.0

        f_n = np.where(lt > 0, ln / np.maximum(lt, 1e-300), 0.0)
        G = (pc[:, 1:] - pc[:, :-1]) / dx + d_rho * w2 * rf
        # Near equilibrium G ~ 0 and a hard switch would flip from one
        # Newton iterate to the next; blend the two sides smoothly over
        # a band that is tiny next to the centrifugal gradient. The flux
        # there is ~0 either way.
        th = 0.5 * (1.0 + np.tanh(G / (1e-4 * d_rho * w2 * r1)))
        ln_b = th * ln[:, 1:] + (1.0 - th) * ln[:, :-1]
        lw_b = th * lw[:, :-1] + (1.0 - th) * lw[:, 1:]
        den = ln_b + lw_b
        M_f = np.where(den > 0, ln_b * lw_b / np.maximum(den, 1e-300), 0.0)
        un = np.empty((Sm.shape[0], N + 1))
        f_up = np.where(back[:, None], f_n[:, 1:], f_n[:, :-1])
        un[:, 0] = np.where(back, f_n[:, 0] * u_T, u_T)
        un[:, 1:-1] = f_up * u_T[:, None] - M_f * G
        un[:, -1] = 0.0
        return un, u_T

    def fluxes_imb(Sm, w2):
        """
        Imbibition: the wetting phase (injected, S = S_inj) enters at the
        outer face r2 from a reservoir whose pressure is hydrostatic from
        r1; the non-wetting phase leaves at the inner face r1, where
        p_n = p_w = 0 (Pc = 0). u_T is normally negative (inward).
        Returns the injected (wetting) flux at the N+1 faces and u_T.
        """
        ln = k * kr_n_fn(Sm) / mu_n
        lw = k * kr_w_fn(Sm) / mu_w
        lt = ln + lw
        pc = np.asarray(pc_mbar(Sm), dtype=float) * MBAR_TO_PA
        ln_fc = 0.5 * (ln[:, :-1] + ln[:, 1:])
        lw_fc = 0.5 * (lw[:, :-1] + lw[:, 1:])
        lt_fc = np.maximum(ln_fc + lw_fc, 1e-300)
        # p_w(r2) = E - u_T B must equal 1/2 rho_w w^2 (r2^2 - r1^2)
        E = (0.5 * rho_n * w2 * (rc[0] ** 2 - r1 * r1)
             + np.sum((lw_fc * (pc[:, 1:] - pc[:, :-1])
                       + dx * (ln_fc * rho_n + lw_fc * rho_w) * w2 * rf)
                      / lt_fc, axis=1)
             - pc[:, -1]
             + 0.5 * rho_w * w2 * (r2 * r2 - rc[-1] ** 2))
        target = 0.5 * rho_w * w2 * (r2 * r2 - r1 * r1)
        ln_out = ln[:, 0]
        B = (0.5 * dx / np.maximum(ln_out, 1e-300)
             + np.sum(dx / lt_fc, axis=1) + 0.5 * dx / lam_in)
        u_T = np.where(ln_out > 0.0, (E - target) / B, 0.0)
        back = u_T > 0.0                       # outward: not the usual case

        f_w = np.where(lt > 0, lw / np.maximum(lt, 1e-300), 0.0)
        G = (pc[:, 1:] - pc[:, :-1]) / dx + d_rho * w2 * rf
        th = 0.5 * (1.0 + np.tanh(G / (1e-4 * d_rho * w2 * r1)))
        ln_b = th * ln[:, 1:] + (1.0 - th) * ln[:, :-1]
        lw_b = th * lw[:, :-1] + (1.0 - th) * lw[:, 1:]
        den = ln_b + lw_b
        M_f = np.where(den > 0, ln_b * lw_b / np.maximum(den, 1e-300), 0.0)
        uw = np.empty((Sm.shape[0], N + 1))
        f_up = np.where(back[:, None], f_w[:, :-1], f_w[:, 1:])
        uw[:, 0] = 0.0
        uw[:, 1:-1] = f_up * u_T[:, None] + M_f * G
        uw[:, -1] = np.where(back, f_w[:, -1] * u_T, u_T)
        return uw, u_T

    if imb:
        fluxes = fluxes_imb

    def residual(Sm, S_old, dt, w2):
        un, u_T = fluxes(Sm, w2)
        return (phi * dx * (Sm - S_old[None, :]) / dt
                + un[:, 1:] - un[:, :-1]), u_T

    eye = np.eye(N)
    eps = 1e-7

    def newton(S_old, dt, w2):
        """
        Converged when the largest cell residual, in saturation units
        (|R| dt / (phi dx), the CNV measure of MRST and commercial
        simulators), is below cnv_tol, and the residual summed over the
        core (the volume balance, MRST's MB measure) is below mb_tol.
        MRST's defaults are 1e-3 and 1e-7.
        """
        S = S_old.copy()
        scale = dt / (phi * dx)
        for it in range(1, max_iter + 1):
            # One-sided differences pointing into the allowed range.
            h = np.where(S + eps <= s_max, eps, -eps)
            batch = np.vstack([S[None, :], S[None, :] + h[:, None] * eye])
            R, u_T = residual(batch, S_old, dt, w2)
            R0 = R[0]
            if (np.max(np.abs(R0)) * scale < cnv_tol
                    and abs(np.sum(R0)) * scale / N < mb_tol):
                return S, float(u_T[0]), it
            J = (R[1:] - R0[None, :]).T / h[None, :]
            try:
                dS = np.linalg.solve(J, -R0)
            except np.linalg.LinAlgError:
                return None, None, it
            S = np.clip(S + dS, s_ir, s_max)
        return None, None, max_iter

    S = np.full(N, s_ir, dtype=float)
    t = 0.0
    out_vol = 0.0
    n_steps = n_newton = 0

    def sw_of(Sv):                    # wetting saturation from S_inj
        return Sv if imb else 1.0 - Sv

    rec_t, rec_prod, rec_sw = [0.0], [0.0], [float(np.mean(sw_of(S)))]
    rec_rpm = [float(cf_inputs["schedule"][0]["rpm"])]
    prof_t, prof_s = [0.0], [sw_of(S.copy())]
    steps_out = []

    def produced_ml(Sv):
        return float((np.mean(Sv) - s_ir) * PV * 1e6)

    t_step_start = 0.0
    for st in cf_inputs["schedule"]:
        rpm = float(st["rpm"])
        w2 = rpm_to_rad_s(rpm) ** 2
        t_end = t_step_start + float(st["hours"]) * H_TO_S
        dt_cap = float(st["hours"]) * H_TO_S / 40.0   # keep a usable record
        snap_times = list(np.linspace(t_step_start, t_end,
                                      n_profiles_per_step + 1)[1:])
        dt = dt_first_s
        while t < t_end - 1e-6:
            dt = min(dt, dt_cap, t_end - t)
            if snap_times and snap_times[0] - t > 1e-6:
                dt = min(dt, snap_times[0] - t)
            S_new, u_T, its = newton(S, dt, w2)
            n_newton += its
            if S_new is None:
                dt *= 0.5
                if dt < 1e-6:
                    raise RuntimeError(
                        f"The centrifuge solver failed to converge at "
                        f"{t / H_TO_S:.3f} h ({rpm:g} rpm).")
                continue
            dS_max = float(np.max(np.abs(S_new - S)))
            S = S_new
            out_vol += (-u_T if imb else u_T) * A * dt   # produced flow
            t += dt
            n_steps += 1
            if n_steps > max_steps:
                raise RuntimeError(f"Centrifuge run passed {max_steps} "
                                   f"time steps.")
            rec_t.append(t)
            rec_prod.append(produced_ml(S))
            rec_sw.append(float(np.mean(sw_of(S))))
            rec_rpm.append(rpm)
            while snap_times and t >= snap_times[0] - 1e-6:
                prof_t.append(t)
                prof_s.append(sw_of(S.copy()))
                snap_times.pop(0)
            grow = 2.0 if dS_max <= 0 else min(2.0, dS_target / dS_max)
            dt *= max(grow, 0.5) if its <= 6 else 0.7

        _, _, sw_eq = equilibrium_profile(cf_inputs, rpm)
        steps_out.append({
            "rpm": rpm, "hours": float(st["hours"]),
            "t_end_h": t / H_TO_S,
            "pc_inlet_mbar": inlet_pc_mbar(rpm, r1 / CM_TO_M,
                                           r2 / CM_TO_M, rho_w, rho_n,
                                           "imbibition" if imb
                                           else "drainage"),
            "Sw_avg_sim": float(np.mean(sw_of(S))),
            "Sw_avg_eq": sw_eq,
            "prod_sim_ml": produced_ml(S),
            "prod_eq_ml": float(((sw_eq - s_ir) if imb
                                 else (1.0 - s_ir - sw_eq)) * PV * 1e6),
        })
        t_step_start = t_end
        t = t_end

    return {
        "t_h": np.asarray(rec_t) / H_TO_S,
        "prod_ml": np.asarray(rec_prod),
        "Sw_avg": np.asarray(rec_sw),
        "rpm_t": np.asarray(rec_rpm),
        "steps": steps_out,
        "r_cm": rc / CM_TO_M,
        "r1_cm": r1 / CM_TO_M, "r2_cm": r2 / CM_TO_M,
        "profiles_t_h": np.asarray(prof_t) / H_TO_S,
        "profiles_Sw": np.asarray(prof_s),
        "PV_ml": PV * 1e6,
        "process_type": "imbibition" if imb else "drainage",
        "n_steps": n_steps,
        "n_newton": n_newton,
        "mass_balance_ml": out_vol * 1e6 - produced_ml(S),
    }


def production_at(res, t_h):
    """Produced volume [ml] at times t_h, from the per-step record."""
    return np.interp(t_h, res["t_h"], res["prod_ml"])