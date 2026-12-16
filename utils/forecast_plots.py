"""
Charts for posterior prediction and the forecast test (Step 3.4).

    build_prediction_chart   dP(t): predictive band, model band, median,
                             best fit (MAP), truth (synthetic), measured
                             points split into history and held-out
    build_kr_band_chart      kr_inj and kr_disp with their 90% bands

Style and layout come from utils.plotting, as for every other chart.
"""

import numpy as np
import plotly.graph_objects as go

from utils.plotting import COLOR_AXIS, COLOR_DISP, COLOR_INJ, COLOR_REF, \
    _apply_layout

PRED_FILL = "rgba(45, 212, 191, 0.14)"      # teal, light: with noise
MODEL_FILL = "rgba(45, 212, 191, 0.34)"     # teal, darker: model only
DISP_FILL = "rgba(251, 146, 60, 0.26)"


def _band(x, lo, hi, fill, name):
    return [
        go.Scatter(x=x, y=hi, mode="lines", line=dict(width=0),
                   showlegend=False, hoverinfo="skip"),
        go.Scatter(x=x, y=lo, mode="lines", line=dict(width=0),
                   fill="tonexty", fillcolor=fill, name=name,
                   hoverinfo="skip"),
    ]


def build_prediction_chart(pred):
    t = pred["t_grid"]
    med, mlo, mhi = pred["model_band"]
    _, plo, phi = pred["pred_band"]
    traces = (_band(t, plo, phi, PRED_FILL,
                    "90% predictive band (with noise)")
              + _band(t, mlo, mhi, MODEL_FILL, "90% model band")
              + [go.Scatter(x=t, y=med, mode="lines",
                            line=dict(color=COLOR_INJ, width=2.6),
                            name="posterior median",
                            hovertemplate="t=%{x:.2f} min<br>ΔP=%{y:.2f} "
                                          "mbar<extra></extra>")])
    if pred.get("map_curve") is not None:
        tm, dm = pred["map_curve"]
        traces.append(go.Scatter(x=tm, y=dm, mode="lines",
                                 line=dict(color=COLOR_AXIS, width=1.6,
                                           dash="dot"),
                                 name="best fit (MAP)"))
    if pred.get("truth_curve") is not None:
        tt, dt = pred["truth_curve"]
        traces.append(go.Scatter(x=tt, y=dt, mode="lines",
                                 line=dict(color=COLOR_REF, width=1.6,
                                           dash="dash"),
                                 name="truth"))

    t_obs, y_obs, ts = pred["t_obs"], pred["y_obs"], pred["t_split"]
    hist = (t_obs <= ts) if ts is not None else np.ones(t_obs.size, bool)
    traces.append(go.Scatter(
        x=t_obs[hist], y=y_obs[hist], mode="markers",
        marker=dict(color=COLOR_AXIS, size=6),
        name="measured — fitted" if ts is not None else "measured",
        hovertemplate="t=%{x:.2f} min<br>ΔP=%{y:.2f} mbar<extra></extra>"))
    if ts is not None and np.any(~hist):
        traces.append(go.Scatter(
            x=t_obs[~hist], y=y_obs[~hist], mode="markers",
            marker=dict(color=COLOR_REF, size=7, symbol="diamond-open",
                        line=dict(width=1.6)),
            name="measured — held out",
            hovertemplate="t=%{x:.2f} min<br>ΔP=%{y:.2f} mbar"
                          "<extra></extra>"))

    fig = go.Figure(traces)
    if ts is not None:
        fig.add_vline(x=ts, line=dict(color=COLOR_AXIS, width=1, dash="dot"),
                      annotation_text="history | forecast",
                      annotation_position="top",
                      annotation_font=dict(color=COLOR_AXIS,
                                           family="Courier New", size=11))
    y_max = float(np.nanmax([np.nanmax(phi), np.nanmax(y_obs)])) * 1.08
    _apply_layout(fig, "<b>Time [min]</b>", "<b>ΔP [mbar]</b>",
                  (0.0, float(max(t[-1], t_obs.max()))), (0.0, y_max),
                  "Posterior prediction of the pressure drop",
                  showlegend=True, height=460)
    fig.update_layout(legend=dict(x=0.98, xanchor="right"))
    return fig


def build_kr_band_chart(kb, inj_name="injected", disp_name="displaced"):
    S = kb["S_inj"]
    mi, li, hi_ = kb["inj"]
    md, ld, hd = kb["disp"]
    traces = (_band(S, li, hi_, MODEL_FILL, f"kr_inj ({inj_name}) 90%")
              + [go.Scatter(x=S, y=mi, mode="lines",
                            line=dict(color=COLOR_INJ, width=2.6),
                            name=f"kr_inj median")]
              + _band(S, ld, hd, DISP_FILL, f"kr_disp ({disp_name}) 90%")
              + [go.Scatter(x=S, y=md, mode="lines",
                            line=dict(color=COLOR_DISP, width=2.6),
                            name=f"kr_disp median")])
    fig = go.Figure(traces)
    for x, label in ((kb["S_inj_r"], "S_r,inj"),
                     (1.0 - kb["S_disp_r"], "1-S_r,disp")):
        fig.add_vline(x=x, line=dict(color=COLOR_AXIS, width=1, dash="dot"),
                      annotation_text=label, annotation_position="top",
                      annotation_font=dict(color=COLOR_AXIS,
                                           family="Courier New", size=11))
    y_max = float(max(np.nanmax(hi_), np.nanmax(hd), 1e-3)) * 1.05
    _apply_layout(fig, "<b>S_inj  [-]</b>", "<b>kr  [-]</b>",
                  (0.0, 1.0), (0.0, y_max),
                  "Relative permeability — posterior 90% bands",
                  showlegend=True, height=420)
    # Lower right stays empty: kr_disp has fallen to zero there and the
    # kr_inj band sits above it.
    fig.update_layout(legend=dict(x=0.98, xanchor="right", y=0.03,
                                  yanchor="bottom"))
    return fig


def build_split_chart(t, dp, t_split):
    """Measured dP with the history and forecast periods marked, for
    choosing the split before anything is run."""
    t = np.asarray(t, dtype=float)
    dp = np.asarray(dp, dtype=float)
    hist = t <= t_split
    fig = go.Figure([
        go.Scatter(x=t[hist], y=dp[hist], mode="markers",
                   marker=dict(color=COLOR_AXIS, size=6),
                   name=f"history — fitted ({int(hist.sum())} points)",
                   hovertemplate="t=%{x:.2f} min<br>ΔP=%{y:.2f} mbar"
                                 "<extra></extra>"),
        go.Scatter(x=t[~hist], y=dp[~hist], mode="markers",
                   marker=dict(color=COLOR_REF, size=7,
                               symbol="diamond-open", line=dict(width=1.6)),
                   name=f"forecast period — held out "
                        f"({int((~hist).sum())} points)",
                   hovertemplate="t=%{x:.2f} min<br>ΔP=%{y:.2f} mbar"
                                 "<extra></extra>"),
    ])
    fig.add_vrect(x0=0.0, x1=t_split, fillcolor="rgba(11, 16, 20, 0.05)",
                  line_width=0)
    fig.add_vline(x=t_split, line=dict(color=COLOR_AXIS, width=1,
                                       dash="dot"),
                  annotation_text="history | forecast",
                  annotation_position="top",
                  annotation_font=dict(color=COLOR_AXIS,
                                       family="Courier New", size=11))
    _apply_layout(fig, "<b>Time [min]</b>", "<b>ΔP [mbar]</b>",
                  (0.0, float(t.max())), (0.0, float(np.nanmax(dp)) * 1.08),
                  "Measured data: history and forecast periods",
                  showlegend=True, height=380)
    fig.update_layout(legend=dict(x=0.98, xanchor="right"))
    return fig