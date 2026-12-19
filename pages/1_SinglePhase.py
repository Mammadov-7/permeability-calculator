"""
CoreFlood Lab — Permeability Matching Tool (single-phase).

EOS-aware compressibility:
    - Incompressible fluids (liquids): user-supplied c, used verbatim.
    - Gases: c computed by the selected EOS (ideal gas, Peng-Robinson,
      GERG-2008 or the CoolProp reference equation) once per timestep
      at the mean cell pressure of the previous step. Field shown
      grayed out; override checkbox allows entering a manual value
      (e.g. lab-measured c) when the built-in EOS is not appropriate.
    - For gases an "EOS comparison" table evaluates every available
      model at the back-pressure and temperature, side by side.
"""

import json

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

from calculators.absolute_perm import match_permeability, diffusion_time_s
from utils.eos import (
    make_eos, available_eos_models, EOS_LABELS, EOS_SHORT,
    reference_fluid_properties, classify_state,
)
from utils.phases import phase_picker, io_buttons
from utils.plotting import show_chart
from utils.ui import (
    inject_shared_css, render_header, input_row, injection_rate_row,
)
from utils.units import (
    LENGTH_TO_CM, AREA_TO_CM2, POROSITY_TO_FRACTION,
    COMPRESSIBILITY_TO_INV_PA,
    VOLUME_TO_ML, TIME_TO_MIN, PRESSURE_TO_BAR, DP_TO_MBAR,
    TEMPERATURE_UNITS,
    convert, convert_injection_rate, convert_temperature,
)

# ── Page config ─────────────────────────────────────────────────────────────
from utils.maintenance import maintenance_gate
maintenance_gate()

from utils.studio import parameter_label, validate_record
render_header("CoreFlood Lab — Permeability Matching Tool")

tab_abs, tab_about = st.tabs(["Absolute Permeability", "About Model"])


# ── Plotly chart builders ───────────────────────────────────────────────────
AXIS_TITLE_FONT = dict(color="#0B1014", family="Segoe UI", size=15)
AXIS_TICK_FONT  = dict(color="#0B1014", family="Segoe UI", size=13)


def _apply_layout(fig, t_max, y_max, title, t_min_log=None):
    """t_min_log: None for a linear time axis from 0; otherwise the
    first time shown on a logarithmic time axis."""
    if t_min_log is None:
        x_axis_extra = dict(range=[0, t_max], type="linear")
    else:
        x_axis_extra = dict(range=[np.log10(t_min_log), np.log10(t_max)],
                            type="log")
    fig.update_layout(
        title=dict(text=title, font=dict(family="Segoe UI",
                                         color="#111827", size=14)),
        xaxis=dict(
            title=dict(text="<b>Time [min]</b>", font=AXIS_TITLE_FONT),
            tickfont=AXIS_TICK_FONT,
            gridcolor="#D1D5DB", zerolinecolor="#0B1014",
            linecolor="#0B1014", **x_axis_extra,
        ),
        yaxis=dict(
            title=dict(text="<b>ΔP [mbar]</b>", font=AXIS_TITLE_FONT),
            tickfont=AXIS_TICK_FONT,
            gridcolor="#D1D5DB", zerolinecolor="#0B1014",
            linecolor="#0B1014", range=[0, y_max],
        ),
        plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF",
        font=dict(family="Segoe UI"),
        height=420, margin=dict(l=80, r=40, t=50, b=70),
        showlegend=False,
    )


def build_empty_chart(t_max, target_dp):
    fig = go.Figure()
    fig.add_hline(
        y=target_dp,
        line=dict(color="#DC2626", width=2, dash="dash"),
        annotation_text=f"<b>target {target_dp:.2f} mbar</b>",
        annotation_position="top right",
        annotation_font=dict(color="#DC2626", family="Segoe UI", size=12),
    )
    _apply_layout(fig, t_max, max(target_dp * 1.25, 1.0),
                  "Awaiting simulation…")
    return fig


def build_animated_chart(t_arr, dp_arr, t_max, target_dp, k_value,
                         log_time=False):
    t_min_log = None
    if log_time:
        # A log axis cannot show t = 0: drop the origin point.
        keep = [i for i, t in enumerate(t_arr) if t > 0]
        t_arr = [t_arr[i] for i in keep]
        dp_arr = [dp_arr[i] for i in keep]
        t_min_log = t_arr[0]
    n_total  = len(t_arr)
    n_frames = 60
    step     = max(1, n_total // n_frames)
    frame_indices = list(range(2, n_total, step))
    if not frame_indices or frame_indices[-1] != n_total:
        frame_indices.append(n_total)

    frames = [
        go.Frame(
            data=[go.Scatter(
                x=list(t_arr[:i]), y=list(dp_arr[:i]),
                mode="lines",
                line=dict(color="#16A34A", width=2.8),
            )],
            name=str(i),
        )
        for i in frame_indices
    ]

    fig = go.Figure(
        data=[go.Scatter(
            x=[t_arr[0]], y=[dp_arr[0]], mode="lines",
            line=dict(color="#16A34A", width=2.8), name="simulated",
            hovertemplate="t = %{x:.2f} min<br>ΔP = %{y:.2f} mbar"
                          "<extra></extra>",
        )],
        frames=frames,
    )

    fig.add_hline(
        y=target_dp,
        line=dict(color="#DC2626", width=2, dash="dash"),
        annotation_text=f"<b>target {target_dp:.2f} mbar</b>",
        annotation_position="top right",
        annotation_font=dict(color="#DC2626", family="Segoe UI", size=12),
    )

    y_top = max(target_dp * 1.25, max(dp_arr) * 1.1)
    _apply_layout(fig, t_max, y_top,
                  f"History-Matched Result — k = {k_value:.2f} mD",
                  t_min_log=t_min_log)
    return fig


# ── EOS comparison readout ──────────────────────────────────────────────────
# Reference for the "Z vs reference" column, best first. CoolProp carries
# the reference pure-fluid equation (REFPROP's default); GERG-2008 is the
# fallback when CoolProp is not installed.
_REFERENCE_ORDER = ("coolprop", "gerg2008")

# Warn when the library viscosity differs from the reference viscosity at
# the run conditions by more than this fraction. k scales linearly with
# viscosity, so a 10% viscosity error is a 10% error in the matched k.
VISCOSITY_WARN_FRAC = 0.10


def _state_label(eos_info, rho, ref, P_Pa, T_K):
    """State for one table row: classified from that model's own density
    against the reference critical point when CoolProp is available,
    otherwise from the model's own liquid-like flag."""
    if rho is None:
        return "—"
    if ref is not None:
        return classify_state(rho, P_Pa, T_K, ref["rho_c_kg_m3"],
                              ref["T_c_K"], ref["p_c_Pa"])
    return "liquid-like" if eos_info["phase_guess"] == "liquid-like" \
        else "gas"


def eos_comparison_table(phase, models, selected, P_Pa, T_K):
    """
    Evaluate every available EOS for a gas phase at one (P, T) and return
    a DataFrame for display, the name of the reference model used (or
    None), and the CoolProp reference properties (or None). A model that
    fails at this (P, T) gets a row saying so rather than breaking the
    page.
    """
    ref_props = reference_fluid_properties(phase, P_Pa, T_K)
    reference = next((m for m in _REFERENCE_ORDER if m in models), None)
    z_ref = None
    if reference is not None:
        try:
            z_ref = make_eos(reference, phase=phase).get_z_factor(P_Pa, T_K)
        except (ValueError, ImportError):
            z_ref = None

    rows = []
    for m in models:
        try:
            eos = make_eos(m, phase=phase)
            info = eos.root_info(P_Pa, T_K)
            z = info["Z"]
            c = eos.get_compressibility(P_Pa, T_K)
            rho = eos.get_density(P_Pa, T_K)
            rows.append({
                "EOS": EOS_SHORT.get(m, m),
                "Z": f"{z:.4f}",
                "c [1/Pa]": f"{c:.3e}",
                "c vs ideal": f"{(c * P_Pa - 1.0) * 100.0:+.2f} %",
                "ρ [kg/m³]": "—" if rho is None else f"{rho:.3f}",
                "Z vs ref.": ("—" if z_ref is None or m == reference
                              else f"{(z / z_ref - 1.0) * 100.0:+.2f} %"),
                "State": _state_label(info, rho, ref_props, P_Pa, T_K),
                "In use": "◀" if m == selected else "",
            })
        except (ValueError, ImportError) as e:
            rows.append({"EOS": EOS_SHORT.get(m, m), "Z": "failed",
                         "c [1/Pa]": str(e)[:60], "c vs ideal": "",
                         "ρ [kg/m³]": "", "Z vs ref.": "", "State": "",
                         "In use": "◀" if m == selected else ""})
    return pd.DataFrame(rows), reference, ref_props


def viscosity_warning_text(phase_name, mu_in_use_cP, ref, P_Pa, T_K, k_mD):
    """
    Warning text when the viscosity in use is off from the reference
    viscosity at the run conditions, else None. The matched k scales with
    the viscosity used, so the corrected estimate is k * mu_ref / mu_used.
    """
    if ref is None or mu_in_use_cP <= 0:
        return None
    ratio = ref["mu_cP"] / mu_in_use_cP
    if abs(ratio - 1.0) <= VISCOSITY_WARN_FRAC:
        return None
    return (
        f"Viscosity check: at {P_Pa / 1e5:.2f} bar and "
        f"{T_K - 273.15:.2f} °C, {phase_name} is {ref['state']} with a "
        f"reference viscosity of {ref['mu_cP']:.4f} cP, but "
        f"{mu_in_use_cP:.4f} cP is in use. The matched k scales with "
        f"viscosity, so it is off by a factor of {ratio:.2f} — the true "
        f"k is closer to {k_mD * ratio:.2f} mD. Enter "
        f"{ref['mu_cP']:.4f} cP in the Viscosity field and run again."
    )


# ── Absolute Permeability tab ───────────────────────────────────────────────
with tab_abs:
    left, right = st.columns([1.4, 1])

    with left:
        st.markdown('<div class="section-label">INPUT PARAMETERS</div>',
                    unsafe_allow_html=True)

        st.markdown('<div class="group-label">Core Geometry</div>',
                    unsafe_allow_html=True)
        L_val,   L_unit   = input_row("Length",   6.0,  LENGTH_TO_CM,        "L")
        A_val,   A_unit   = input_row("Area",     11.4, AREA_TO_CM2,         "A")
        phi_val, phi_unit = input_row("Porosity", 0.20, POROSITY_TO_FRACTION,"phi")

        st.markdown('<div class="group-label">Phase</div>',
                    unsafe_allow_html=True)
        phase = phase_picker("op_phase", default="Water (fresh)")

        st.markdown('<div class="group-label">Compressibility</div>',
                    unsafe_allow_html=True)

        # Show what EOS is in use and let the user override if they want.
        eos_options = available_eos_models(phase)

        _default = phase["eos_model"]
        eos_model = st.selectbox(
            "EOS model", eos_options,
            index=(eos_options.index(_default)
                   if _default in eos_options else 0),
            key=f"eos_choice_{phase['name']}",
            format_func=lambda m: EOS_LABELS.get(m, m),
        )

        if eos_model in ("peng_robinson", "gerg2008", "coolprop"):
            st.caption(
                f"{EOS_SHORT[eos_model]} supplies c and density. Viscosity "
                "stays the constant value from the phase library."
            )
        elif (phase["eos_model"] != "incompressible"
              and eos_options == ["ideal_gas"]):
            st.caption("This phase has no critical properties or EOS "
                       "fluid name — only the ideal-gas model is "
                       "available.")

        eos_is_computed = eos_model != "incompressible"

        override = False
        if eos_is_computed:
            override = st.checkbox(
                "Override with manual value",
                value=False, key="c_override",
                help="Uncheck to let the EOS compute c automatically "
                     "from local cell pressure. Check to supply a "
                     "single measured value (e.g. from lab experiment).",
            )

        # Default numeric value for the c field:
        #   - Liquids: use the phase's stored c (falls back to 4.5e-10)
        #   - Gases: use 1/P_out as a placeholder shown to the user
        default_c = phase.get("compressibility_1_per_Pa") or 4.5e-10

        # Field is editable when either (a) EOS is incompressible, or
        # (b) EOS is computed but user turned on override.
        field_editable = (not eos_is_computed) or override

        if field_editable:
            c_val, c_unit = input_row(
                "c", default_c, COMPRESSIBILITY_TO_INV_PA, "c",
                fmt="%.2e",
            )
            c_manual_Pa = convert(c_val, c_unit,
                                  COMPRESSIBILITY_TO_INV_PA)
        else:
            # Read-only display of the EOS-computed value.
            # Show it evaluated at the back-pressure so the user has a
            # sense of magnitude before running.
            st.text_input(
                "c [1/Pa] (computed from EOS at back-pressure)",
                value="computed per timestep — see result card",
                key="c_readonly", disabled=True,
            )
            c_manual_Pa = None      # ignored by IdealGasEOS

        st.markdown('<div class="group-label">Operating Conditions</div>',
                    unsafe_allow_html=True)

        # Temperature input (required for gas EOS; harmless for liquids).
        c1, c2, c3 = st.columns([1.2, 1.5, 1])
        with c1:
            st.markdown('<div class="row-label">Temperature</div>',
                        unsafe_allow_html=True)
        with c2:
            T_val = st.number_input(
                "T", value=20.0, key="T_val",
                label_visibility="collapsed", format="%g",
            )
        with c3:
            T_unit = st.selectbox(
                "T unit", TEMPERATURE_UNITS,
                index=TEMPERATURE_UNITS.index("°C"),
                key="T_unit", label_visibility="collapsed",
            )

        q_val, q_vol_unit, q_time_unit = injection_rate_row(
            "Injection rate", 1.0, VOLUME_TO_ML, TIME_TO_MIN, "op_q",
        )
        p_val,  p_unit  = input_row("Back pressure", 10.0,
                                    PRESSURE_TO_BAR, "p")
        dp_val, dp_unit = input_row("Target ΔP",     50.0,
                                    DP_TO_MBAR,      "dp")
        t_val,  t_unit  = input_row("Sim time",      60.0,
                                    TIME_TO_MIN,     "t",
                                    default_unit="min")

        # Side-by-side EOS readout for gases, at back-pressure and T.
        if len(eos_options) > 1:
            with st.expander("EOS comparison at back-pressure",
                             expanded=False):
                try:
                    _P_cmp_Pa = convert(p_val, p_unit, PRESSURE_TO_BAR) * 1e5
                    _T_cmp_K = convert_temperature(T_val, T_unit)
                except ValueError:
                    _P_cmp_Pa = _T_cmp_K = None
                if _P_cmp_Pa is None or _P_cmp_Pa <= 0 or _T_cmp_K <= 0:
                    st.caption("Enter a valid back-pressure and "
                               "temperature to compare models.")
                else:
                    _df, _ref, _props = eos_comparison_table(
                        phase, eos_options, eos_model, _P_cmp_Pa, _T_cmp_K)
                    st.dataframe(_df, hide_index=True)
                    _mu_line = ""
                    if _props is not None and phase["viscosity_cP"] > 0:
                        _mu_line = (
                            f"Reference viscosity here: "
                            f"{_props['mu_cP']:.4f} cP against "
                            f"{phase['viscosity_cP']:.4f} cP in use "
                            f"({_props['mu_cP'] / phase['viscosity_cP']:.2f}"
                            f"×). "
                        )
                    st.caption(
                        f"Evaluated at {_P_cmp_Pa / 1e5:.2f} bar and "
                        f"{_T_cmp_K - 273.15:.2f} °C. "
                        + (f"'Z vs ref.' is the deviation from "
                           f"{EOS_SHORT[_ref]}. " if _ref else "")
                        + _mu_line
                        + "The choice of EOS does not change the matched "
                          "permeability: the match uses the steady-state "
                          "ΔP, which contains no compressibility term. "
                          "The viscosity does change it."
                    )

        st.markdown("<br>", unsafe_allow_html=True)
        use_face=st.toggle("Use inlet-face pressure",value=True,
            help="Adds the inlet half-cell resistance for pressure taps at the two faces. Switch off to reproduce the original first-cell convention.")
        run = st.button("Run match", type="primary")

    # ── Compute (only if Run pressed) ───────────────────────────────────────
    # The last result is kept in the session together with a fingerprint
    # of every input it came from. A rerun that is not a new match (e.g.
    # ticking the log-time box) shows it again; any change to an input
    # makes the fingerprints differ, so a stale result is never shown.
    _fingerprint = json.dumps(
        [use_face,L_val, L_unit, A_val, A_unit, phi_val, phi_unit,
         q_val, q_vol_unit, q_time_unit, p_val, p_unit, dp_val, dp_unit,
         t_val, t_unit, T_val, T_unit, eos_model, field_editable,
         c_manual_Pa, phase],
        sort_keys=True, default=str,
    )
    result = None
    _saved = st.session_state.get("op_result")
    if not run and _saved and _saved[0] == _fingerprint:
        result = _saved[1]
    if run:
        try:
            L_cm           = convert(L_val,   L_unit,   LENGTH_TO_CM)
            A_cm2          = convert(A_val,   A_unit,   AREA_TO_CM2)
            phi_frac       = convert(phi_val, phi_unit, POROSITY_TO_FRACTION)
            mu_cP          = phase["viscosity_cP"]
            q_ml_min       = convert_injection_rate(q_val, q_vol_unit,
                                                    q_time_unit)
            P_out_bar      = convert(p_val,   p_unit,   PRESSURE_TO_BAR)
            target_dp_mbar = convert(dp_val,  dp_unit,  DP_TO_MBAR)
            total_time_min = convert(t_val,   t_unit,   TIME_TO_MIN)
            T_K            = convert_temperature(T_val, T_unit)
        except ValueError as e:
            st.error(f"Unit error: {e}")
            st.stop()

        if min(L_cm,A_cm2,phi_frac,mu_cP,q_ml_min,P_out_bar,target_dp_mbar,total_time_min,T_K)<=0 or phi_frac>=1:
            st.error("Enter positive physical inputs and a porosity strictly between zero and one.")
            st.stop()
        # Build the EOS. Override wins if enabled.
        if field_editable and c_manual_Pa is not None:
            # User supplied a specific c → treat as incompressible for solve.
            eos = make_eos("incompressible", c_user_Pa=c_manual_Pa)
        else:
            eos = make_eos(eos_model,
                           c_user_Pa=phase.get("compressibility_1_per_Pa"),
                           phase=phase)

        with st.spinner("Running Nelder-Mead optimisation…"):
            k, t_arr, dp_arr, n_iter = match_permeability(
                L_cm=L_cm, A_cm2=A_cm2, phi=phi_frac,
                mu_cP=mu_cP, eos=eos, T_K=T_K,
                q_ml_min=q_ml_min, P_out_bar=P_out_bar,
                total_time_mins=total_time_min,
                target_dp_mbar=target_dp_mbar, inlet_face=use_face,
            )

        final_dp  = dp_arr[-1]
        error_pct = abs(final_dp - target_dp_mbar) / target_dp_mbar * 100.0
        # Report the c that the EOS *actually used* at the final pressure.
        P_final_Pa = (final_dp + P_out_bar * 1000.0) * 100.0   # mbar → Pa
        c_used = eos.get_compressibility(P_final_Pa, T_K)
        state = eos.root_info(P_final_Pa, T_K)
        # Viscosity check against the reference equation. Independent of
        # the EOS choice: it applies to any phase with a CoolProp name.
        ref_props = reference_fluid_properties(phase, P_final_Pa, T_K)
        _t_s = [t * 60.0 for t in t_arr]
        result = {
            "first_dt_s": _t_s[1] - _t_s[0],
            "last_dt_s": _t_s[-1] - _t_s[-2],
            "tau_s": diffusion_time_s(
                k, L_cm / 100.0, mu_cP * 1e-3, phi_frac,
                eos.get_compressibility(P_out_bar * 1e5, T_K)),
            "mu_warning": viscosity_warning_text(
                phase["name"], mu_cP, ref_props, P_final_Pa, T_K, k),
            "mu_checked": ref_props is not None,
            "z_used": state["Z"], "two_phase": state["two_phase"],
            "liquid_like": state["phase_guess"] == "liquid-like",
            "is_gas_eos": eos.name != "incompressible",
            "c_dev_pct": (c_used * P_final_Pa - 1.0) * 100.0,
            "k": k, "t_arr": t_arr, "dp_arr": dp_arr,
            "n_iter": n_iter, "final_dp": final_dp, "error_pct": error_pct,
            "target_dp": target_dp_mbar, "total_time": total_time_min,
            "c_used": c_used, "eos_name": eos.name, "phase": phase["name"],
        }
        st.session_state["op_result"] = (_fingerprint, result)

    # ── Right column: results ───────────────────────────────────────────────
    with right:
        st.markdown('<div class="section-label">MATCHING RESULT</div>',
                    unsafe_allow_html=True)

        if result:
            st.caption("Inlet face to outlet face" if use_face else "Legacy · first cell centre to outlet face")
            if result["total_time"]*60 < 5*result["tau_s"]:
                st.warning("Duration is shorter than five diffusion times. Check whether pressure has stabilized.")
            if result['error_pct']>0.1:
                st.warning("The terminal pressure misses the target by more than 0.1%. Inspect the match.")
            # Z and "c vs ideal" compare against an ideal gas, which is
            # meaningless for a liquid's constant c — show them for gas
            # EOS models only.
            _row = ('<div style="display: flex; justify-content: '
                    'space-between;"><span style="color:#53697C;">{}'
                    '</span><span>{}</span></div>')
            gas_rows = (
                _row.format("Z factor", f"{result['z_used']:.4f}")
                + _row.format("c vs ideal", f"{result['c_dev_pct']:+.2f} %")
            ) if result["is_gas_eos"] else ""
            st.markdown(
                f"""
                <div class="result-box">
                  <div class="result-label">OPTIMIZED PERMEABILITY</div>
                  <div class="result-k">k = {result['k']:.2f} mD</div>
                </div>
                <div style="font-size: 13px; line-height: 1.9;">
                  <div style="display: flex; justify-content: space-between;"><span style="color:#53697C;">Phase</span><span>{result['phase']}</span></div>
                  <div style="display: flex; justify-content: space-between;"><span style="color:#53697C;">EOS</span><span>{result['eos_name']}</span></div>
                  {gas_rows}
                  <div style="display: flex; justify-content: space-between;"><span style="color:#53697C;">Target ΔP</span><span>{result['target_dp']:.2f} mbar</span></div>
                  <div style="display: flex; justify-content: space-between;"><span style="color:#53697C;">Final ΔP</span><span>{result['final_dp']:.2f} mbar</span></div>
                  <div style="display: flex; justify-content: space-between;"><span style="color:#53697C;">Error</span><span style="color:#006FBE;">{result['error_pct']:.2f} %</span></div>
                  <div style="display: flex; justify-content: space-between;"><span style="color:#53697C;">Objective calls</span><span>{result['n_iter']}</span></div>
                </div>
                <br>
                <div class="status-pill">● STATUS: MATCH ACHIEVED</div>
                """,
                unsafe_allow_html=True,
            )
            if result["mu_warning"]:
                st.warning(result["mu_warning"])
            elif result["mu_checked"]:
                pass    # viscosity verified within tolerance — no warning
            elif result["liquid_like"]:
                # Fallback when CoolProp is unavailable for this phase.
                st.warning(
                    "At these conditions the EOS puts the fluid in a "
                    "liquid-like state. The viscosity in use is the "
                    "phase library's gas value, so the matched k is off "
                    "by roughly the ratio of the true liquid viscosity "
                    "to that gas value (4.6× for CO₂ at 20 °C and "
                    "60 bar). Enter a liquid viscosity for this state, "
                    "or raise the temperature or lower the pressure."
                )
            if result["two_phase"] and not result["liquid_like"]:
                st.info(
                    "The operating point is close to the vapour-liquid "
                    "boundary: the EOS has a second, less stable state "
                    "here. The state with the lower Gibbs energy (the "
                    "gas) was used."
                )
        else:
            st.markdown(
                """
                <div class="result-box">
                  <div class="result-label">OPTIMIZED PERMEABILITY</div>
                  <div class="result-k">— mD</div>
                </div>
                <div class="status-pill status-ready">○ STATUS: READY</div>
                """,
                unsafe_allow_html=True,
            )

    # ── Chart (full-width, below the columns) ───────────────────────────────
    st.markdown('<div class="section-label">DIFFERENTIAL PRESSURE vs TIME</div>',
                unsafe_allow_html=True)

    if result:
        log_time = st.checkbox(
            "Logarithmic time axis", value=False, key="op_log_time",
            help="Shows the start-up transient, which for a gas lasts "
                 "seconds and for a liquid milliseconds — too short to "
                 "see on a linear axis of minutes. Pressure-transient "
                 "software reads transients on log time for the same "
                 "reason.",
        )
        fig = build_animated_chart(
            result["t_arr"], result["dp_arr"],
            result["total_time"], result["target_dp"], result["k"],
            log_time=log_time,
        )
        show_chart(fig, height=460, autoplay=True)
        _n_steps = len(result["t_arr"]) - 1
        if result["last_dt_s"] > 1.01 * result["first_dt_s"]:
            st.caption(
                f"{_n_steps} time steps, growing from "
                f"{result['first_dt_s']:.3g} s to "
                f"{result['last_dt_s']:.3g} s. The first step is a tenth "
                f"of the core's pressure-diffusion time (φ μ c L² / k = "
                f"{result['tau_s']:.3g} s), so the transient is resolved; "
                f"the late, nearly steady part is crossed in long steps."
            )
        else:
            st.caption(
                f"{_n_steps} uniform time steps of "
                f"{result['first_dt_s']:.3g} s: the core's "
                f"pressure-diffusion time (φ μ c L² / k = "
                f"{result['tau_s']:.3g} s) is long next to the simulated "
                f"time, so uniform steps already resolve the transient."
            )
    else:
        try:
            t_max_init     = convert(t_val,  t_unit,  TIME_TO_MIN)
            dp_target_init = convert(dp_val, dp_unit, DP_TO_MBAR)
        except ValueError:
            t_max_init     = 60.0
            dp_target_init = 50.0
        fig = build_empty_chart(t_max_init, dp_target_init)
        show_chart(fig, height=460, autoplay=False)


# ── About Model tab ─────────────────────────────────────────────────────────
with tab_about:
    st.markdown(
        """
        ### About the Model

        Automated history matching for single-phase, compressible flow
        through a 1D porous core sample.

        **Governing equation — Darcy's Law:**

        $$ q = -\\,\\frac{k\\,A}{\\mu}\\,\\frac{\\Delta P}{L} $$

        **Numerical method:**
        - 1D finite-difference discretisation (20 cells)
        - Implicit time stepping (backward Euler), 150 adaptive steps:
          the first is a tenth of the pressure-diffusion time
          φ μ c L² / k and each later one a fixed factor longer, as in
          reservoir simulators' adaptive time-step control
        - Sparse linear solver per time step (`scipy.sparse.linalg.spsolve`)
        - Compressibility from pluggable EOS, evaluated at cell mean
          pressure of the previous timestep (lag-of-one linearisation)

        **EOS options:**
        - *Incompressible* — constant c supplied by the user (typical for
          liquids at core-flood conditions).
        - *Ideal gas* — c = 1/P.
        - *Peng-Robinson* (1976) — cubic EOS from the critical
          properties; lower-Gibbs root selected.
        - *GERG-2008* (Kunz & Wagner 2012) — the natural-gas standard
          (ISO 20765-2), as published, via NIST's AGA8 code.
        - *Reference (CoolProp)* — the most accurate published equation
          for each pure fluid (e.g. Leachman 2009 for H₂, Span–Wagner
          1996 for CO₂), as used by default in NIST REFPROP.

        Gas models evaluate c once per timestep at the mean cell
        pressure of the previous step. The EOS sets only how fast the
        pressure approaches steady state; the matched permeability
        comes from the steady-state ΔP and does not depend on it.

        **History matching:**
        Given a target ΔP measured in the lab, the **Nelder-Mead**
        optimiser searches for the permeability *k* that minimises the
        **squared error** between simulated and target steady-state ΔP.

        **Units:** all inputs are converted internally to the solver's
        expected units (cm, cm², cP, 1/Pa, ml/min, bar, mbar, min, K).
        """
    )