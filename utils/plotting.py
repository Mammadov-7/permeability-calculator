"""
Plotly chart builders for the two-phase calculator.

Visual aesthetic mirrors PermCalc's existing inline charts:
    - white plot background on the dark page
    - Segoe UI typography throughout
    - teal  #006FBE for injected phase / primary data
    - orange #BF6019 for displaced phase / secondary data
    - red   #663998 for reference / measured / target

Functions
---------
build_kr_chart              : static kr_inj / kr_disp vs S_inj.
build_pc_chart              : static Pc(S_inj); log y-scale for drainage
                              unless some value is negative, otherwise
                              linear (Skjaeveland can cross zero into
                              negatives -- a log scale would silently
                              hide the very physics it represents).
build_dp_time_chart         : animated dP vs time.
build_profile_animation     : animated S_inj(x), with slider.
build_history_match_chart   : measured dP (markers) + simulated dP (line).
render_chart_html           : Plotly figure -> HTML string (+ autoplay).
show_chart                  : put a figure on the page in an iframe; the
                              one place that knows which Streamlit call
                              does that (st.iframe from 1.56, the
                              components module before it).
"""

import numpy as np
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st


# -- Style constants --------------------------------------------------------
COLOR_INJ   = "#006FBE"
COLOR_DISP  = "#BF6019"
COLOR_REF   = "#663998"
COLOR_AXIS  = "#334D63"
COLOR_GRID  = "#E0E7EF"
COLOR_BG    = "#FFFFFF"
COLOR_TITLE = "#111827"

AXIS_TITLE_FONT = dict(color=COLOR_AXIS, family="Segoe UI", size=15)
AXIS_TICK_FONT  = dict(color=COLOR_AXIS, family="Segoe UI", size=13)
TITLE_FONT      = dict(family="Segoe UI", color=COLOR_TITLE, size=14)
ANNOT_FONT      = dict(color=COLOR_REF, family="Segoe UI", size=12)


# -- Shared layout ----------------------------------------------------------
def _apply_layout(fig, x_title, y_title, x_range, y_range, title,
                  showlegend=False, y_log=False, height=380):
    y_axis_range = ([np.log10(y_range[0]), np.log10(y_range[1])]
                    if y_log else list(y_range))
    fig.update_layout(
        title=dict(text=title, font=TITLE_FONT),
        xaxis=dict(
            title=dict(text=x_title, font=AXIS_TITLE_FONT),
            tickfont=AXIS_TICK_FONT,
            gridcolor=COLOR_GRID,
            zerolinecolor=COLOR_AXIS,
            linecolor=COLOR_AXIS,
            range=list(x_range),
        ),
        yaxis=dict(
            title=dict(text=y_title, font=AXIS_TITLE_FONT),
            tickfont=AXIS_TICK_FONT,
            gridcolor=COLOR_GRID,
            zerolinecolor=COLOR_AXIS,
            linecolor=COLOR_AXIS,
            range=y_axis_range,
            type="log" if y_log else "linear",
        ),
        plot_bgcolor=COLOR_BG,
        paper_bgcolor=COLOR_BG,
        font=dict(family="Segoe UI"),
        height=height,
        margin=dict(l=80, r=40, t=50, b=70),
        showlegend=showlegend,
        legend=dict(font=dict(family="Segoe UI", color=COLOR_AXIS, size=12),
                    bgcolor="rgba(255,255,255,0.7)",
                    x=0.02, y=0.98, xanchor="left", yanchor="top"),
    )


# -- kr chart (static) ------------------------------------------------------
def build_kr_chart(kr_data, inj_name="Injected", disp_name="Displaced"):
    S = kr_data["S_inj"]
    fig = go.Figure([
        go.Scatter(
            x=S, y=kr_data["kr_inj"], mode="lines",
            line=dict(color=COLOR_INJ, width=2.8),
            name=f"kr_inj ({inj_name})",
            hovertemplate="S_inj=%{x:.3f}<br>kr=%{y:.4f}<extra></extra>",
        ),
        go.Scatter(
            x=S, y=kr_data["kr_disp"], mode="lines",
            line=dict(color=COLOR_DISP, width=2.8),
            name=f"kr_disp ({disp_name})",
            hovertemplate="S_inj=%{x:.3f}<br>kr=%{y:.4f}<extra></extra>",
        ),
    ])
    fig.add_vline(
        x=kr_data["S_inj_r"],
        line=dict(color=COLOR_AXIS, width=1, dash="dot"),
        annotation_text=f"S_r,inj={kr_data['S_inj_r']:.2f}",
        annotation_font=dict(color=COLOR_AXIS, family="Segoe UI", size=11),
        annotation_position="top",
    )
    fig.add_vline(
        x=1.0 - kr_data["S_disp_r"],
        line=dict(color=COLOR_AXIS, width=1, dash="dot"),
        annotation_text=f"1-S_r,disp={1 - kr_data['S_disp_r']:.2f}",
        annotation_font=dict(color=COLOR_AXIS, family="Segoe UI", size=11),
        annotation_position="top",
    )
    y_max = max(
        float(np.nanmax(kr_data["kr_inj"])),
        float(np.nanmax(kr_data["kr_disp"])),
        1e-3,
    ) * 1.05
    _apply_layout(
        fig,
        "<b>S_inj  [-]</b>", "<b>kr  [-]</b>",
        (0.0, 1.0), (0.0, y_max),
        f"Relative permeability curves ({kr_data.get('model_name', 'Corey')})",
        showlegend=True,
    )
    return fig


# -- Pc chart (static; log for drainage, linear for imbibition) -------------
def build_pc_chart(pc_data, S_inj_r, S_disp_r):
    """
    Plot Pc(S_inj).

    Y-axis scale:

        log    -- drainage with no negative value. Brooks-
                  Corey and van Genuchten Pc span several orders of
                  magnitude near the residual saturation, which a log
                  scale reads best.

        linear -- everything else: imbibition, and any drainage curve
                  that goes negative (Skjaeveland under drainage
                  can). A log scale would silently drop the
                  non-positive part and hide the wettability
                  transition Skjaeveland exists to model. A dotted
                  zero line keeps the sign visible.

    The x-axis is always S_inj -- the injected-phase saturation, which
    equals S_w under imbibition (injected = wetting) and 1 - S_w under
    drainage (injected = non-wetting). The chart title notes which
    interpretation applies.
    """
    S  = pc_data["S_inj"]
    Pc = pc_data["Pc_mbar"]
    process_type = pc_data.get("process_type", "drainage")
    mask = (S >= S_inj_r) & (S <= 1.0 - S_disp_r)
    Sm = S[mask]
    Pm = Pc[mask]

    fig = go.Figure([
        go.Scatter(
            x=Sm, y=Pm, mode="lines",
            line=dict(color=COLOR_INJ, width=2.8),
            hovertemplate="S_inj=%{x:.3f}<br>Pc=%{y:.2f} mbar<extra></extra>",
        ),
    ])

    model_name = pc_data.get("model_name", "Brooks-Corey")
    finite = Pm[np.isfinite(Pm)]
    positive = finite[finite > 0.0]
    # Log scale needs no negative values. Zeros are allowed (van
    # Genuchten has Pc = 0 at the fully wetting end, with no entry
    # pressure); a log axis just cannot draw that one point.
    log_ok = (positive.size > 0 and float(np.min(finite)) >= 0.0)
    if process_type == "drainage":
        sat_note = "S_inj = 1 − S_w (injected = non-wetting)"
    else:
        sat_note = "S_inj = S_w (injected = wetting)"
    title = f"Capillary pressure — {process_type} ({model_name}); {sat_note}"

    if process_type == "drainage" and log_ok:
        y_min = max(float(np.min(positive)) * 0.5, 1e-2)
        y_max = float(np.max(positive)) * 2.0
        _apply_layout(
            fig,
            "<b>S_inj  [-]</b>", "<b>Pc  [mbar]</b>",
            (0.0, 1.0), (y_min, y_max),
            title,
            y_log=True,
        )
    else:
        # Linear scale, symmetric around zero when Pc crosses it, with
        # a dotted horizontal reference line at Pc = 0.
        pc_max_abs = max(float(np.max(np.abs(finite))), 1.0) \
            if finite.size else 1.0
        if finite.size and float(np.min(finite)) < 0.0:
            # Pc crosses zero -> symmetric range with a small pad.
            y_min = -pc_max_abs * 1.10
            y_max = +pc_max_abs * 1.10
        else:
            # Pc stayed non-negative (e.g. weak oil-wet contribution
            # under imbibition). Show 0 at the axis to preserve context.
            y_min = 0.0
            y_max = pc_max_abs * 1.10
        _apply_layout(
            fig,
            "<b>S_inj  [-]</b>", "<b>Pc  [mbar]</b>",
            (0.0, 1.0), (y_min, y_max),
            title,
            y_log=False,
        )
        # Zero reference line to make the sign transition visible.
        fig.add_hline(
            y=0.0,
            line=dict(color=COLOR_AXIS, width=1, dash="dot"),
            annotation_text="Pc = 0",
            annotation_font=dict(color=COLOR_AXIS,
                                 family="Segoe UI", size=11),
            annotation_position="right",
        )

    return fig


# -- dP vs time (animated, PermCalc style) ----------------------------------
def build_dp_time_chart(results):
    t  = results["t_min"]
    dp = results["dP_mbar"]
    n  = len(t)
    n_frames = 60
    step = max(1, n // n_frames)
    frame_indices = list(range(2, n, step))
    if not frame_indices or frame_indices[-1] != n:
        frame_indices.append(n)

    frames = [
        go.Frame(
            data=[go.Scatter(
                x=list(t[:i]), y=list(dp[:i]),
                mode="lines",
                line=dict(color=COLOR_INJ, width=2.8),
            )],
            name=str(i),
        )
        for i in frame_indices
    ]
    fig = go.Figure(
        data=[go.Scatter(
            x=[t[0]], y=[dp[0]], mode="lines",
            line=dict(color=COLOR_INJ, width=2.8),
            hovertemplate="t=%{x:.2f} min<br>ΔP=%{y:.2f} mbar<extra></extra>",
        )],
        frames=frames,
    )
    bt_time = results.get("BT_time_min")
    if bt_time is not None:
        fig.add_vline(
            x=bt_time,
            line=dict(color=COLOR_REF, width=2, dash="dash"),
            annotation_text=f"<b>BT at {bt_time:.2f} min</b>",
            annotation_position="top right",
            annotation_font=ANNOT_FONT,
        )
    y_max = float(np.nanmax(dp)) * 1.10
    _apply_layout(
        fig,
        "<b>Time [min]</b>", "<b>ΔP [mbar]</b>",
        (0.0, float(t[-1])), (0.0, y_max),
        "Pressure drop history",
    )
    return fig


# -- Saturation profile (animated, with slider) -----------------------------
def build_profile_animation(results):
    x_cm   = results["x_cm"]
    S_prof = results["S_inj_profiles"]
    t_min  = results["t_min"]
    pvi    = results["PVI"]
    n      = len(t_min)

    n_frames = 50
    step = max(1, n // n_frames)
    frame_indices = list(range(0, n, step))
    if frame_indices[-1] != n - 1:
        frame_indices.append(n - 1)

    frames = []
    for i in frame_indices:
        frames.append(go.Frame(
            data=[go.Scatter(
                x=x_cm, y=S_prof[i], mode="lines",
                line=dict(color=COLOR_INJ, width=2.8),
            )],
            name=f"{i}",
            layout=go.Layout(title=dict(
                text=f"Saturation profile — t = {t_min[i]:.2f} min  "
                     f"(PVI = {pvi[i]:.3f})",
                font=TITLE_FONT,
            )),
        ))

    fig = go.Figure(
        data=[go.Scatter(
            x=x_cm, y=S_prof[0], mode="lines",
            line=dict(color=COLOR_INJ, width=2.8),
            hovertemplate="x=%{x:.2f} cm<br>S_inj=%{y:.3f}<extra></extra>",
        )],
        frames=frames,
    )
    fig.update_layout(
        sliders=[dict(
            active=0,
            currentvalue=dict(
                prefix="t = ",
                font=dict(family="Segoe UI", color=COLOR_AXIS, size=12),
            ),
            pad=dict(t=40),
            steps=[
                dict(
                    method="animate",
                    args=[[f"{i}"],
                          dict(mode="immediate",
                               frame=dict(duration=0, redraw=True),
                               transition=dict(duration=0))],
                    label=f"{t_min[i]:.1f}",
                )
                for i in frame_indices
            ],
        )],
    )
    _apply_layout(
        fig,
        "<b>x [cm]</b>", "<b>S_inj  [-]</b>",
        (0.0, float(x_cm[-1])), (0.0, 1.0),
        f"Saturation profile — t = {t_min[0]:.2f} min  "
        f"(PVI = {pvi[0]:.3f})",
        height=440,
    )
    return fig


# -- History-match (measured markers + fitted line) -------------------------
def build_history_match_chart(measured_t_min, measured_dp_mbar, sim_results):
    sim_t  = sim_results["t_min"]
    sim_dp = sim_results["dP_mbar"]
    measured_t  = np.asarray(measured_t_min,  dtype=float)
    measured_dp = np.asarray(measured_dp_mbar, dtype=float)

    fig = go.Figure([
        go.Scatter(
            x=measured_t, y=measured_dp,
            mode="markers",
            marker=dict(color=COLOR_REF, size=7,
                        line=dict(color=COLOR_AXIS, width=0.5)),
            name="measured",
            hovertemplate="t=%{x:.2f} min<br>ΔP=%{y:.2f} mbar<extra></extra>",
        ),
        go.Scatter(
            x=sim_t, y=sim_dp, mode="lines",
            line=dict(color=COLOR_INJ, width=2.8),
            name="fitted",
            hovertemplate="t=%{x:.2f} min<br>ΔP=%{y:.2f} mbar<extra></extra>",
        ),
    ])
    bt_time = sim_results.get("BT_time_min")
    if bt_time is not None:
        fig.add_vline(
            x=bt_time,
            line=dict(color=COLOR_AXIS, width=1, dash="dot"),
            annotation_text=f"BT at {bt_time:.2f} min",
            annotation_font=dict(color=COLOR_AXIS,
                                 family="Segoe UI", size=11),
            annotation_position="top right",
        )
    x_max = max(float(sim_t[-1]), float(np.max(measured_t)))
    y_max = max(float(np.nanmax(sim_dp)),
                float(np.nanmax(measured_dp))) * 1.10
    _apply_layout(
        fig,
        "<b>Time [min]</b>", "<b>ΔP [mbar]</b>",
        (0.0, x_max), (0.0, y_max),
        "History match — measured vs fitted",
        showlegend=True,
    )
    return fig


# -- HTML conversion + optional autoplay ------------------------------------
def render_chart_html(fig, autoplay=False):
    import os
    fig.update_layout(font_family="Segoe UI, Arial, sans-serif",paper_bgcolor="#ffffff",
                      plot_bgcolor="#ffffff",hoverlabel=dict(bgcolor="white",font_color="#193448"),
                      title_font=dict(size=15,color="#172f46",family="Segoe UI, Arial"))
    fig.update_xaxes(gridcolor="#E0E7EF",automargin=True)
    fig.update_yaxes(gridcolor="#E0E7EF",automargin=True)
    html_str = pio.to_html(
        fig,
        include_plotlyjs="cdn" if os.environ.get("CORE_FLOOD_CDN")=="1" else True,
        auto_play=False,
        full_html=False,
        config={"displayModeBar": "hover","displaylogo":False, "responsive": True},
    )
    if autoplay:
        html_str += """
<script>
(function(){
    function tryStart(attempts){
        var plots = document.getElementsByClassName('plotly-graph-div');
        if ((plots.length === 0 || typeof Plotly === 'undefined') && attempts < 30) {
            setTimeout(function(){ tryStart(attempts + 1); }, 100);
            return;
        }
        if (plots.length > 0 && typeof Plotly !== 'undefined') {
            Plotly.animate(plots[plots.length - 1], null, {
                frame: {duration: 30, redraw: true},
                transition: {duration: 0},
                mode: 'immediate'
            });
        }
    }
    setTimeout(function(){ tryStart(0); }, 200);
})();
</script>
"""
    return "<style>body{margin:0;background:#fff}</style>"+html_str


def show_chart(fig, height, autoplay=False):
    """
    Put a Plotly figure on the page inside an iframe of fixed height.

    The charts are rendered as HTML with Plotly loaded from the CDN, plus
    a small autoplay script for the animated ones, so they need an
    iframe that runs JavaScript. Streamlit 1.56 introduced st.iframe for
    this and deprecated st.components.v1.html; the pinned 1.50 has only
    the latter. Using whichever exists keeps every page working on both,
    so a Streamlit upgrade needs no page edits.

    `fig` may also be an HTML string already produced by
    render_chart_html.
    """
    html_str = fig if isinstance(fig, str) else \
        render_chart_html(fig, autoplay=autoplay)
    if hasattr(st, "iframe"):
        st.iframe(html_str, height=int(height))
    else:
        import streamlit.components.v1 as components
        components.html(html_str, height=int(height), scrolling=False)