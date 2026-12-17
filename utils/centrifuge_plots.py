"""
Charts for the centrifuge page (Phase 4).

    build_production_chart   produced volume vs time, with the speed
                             steps and the analytical equilibrium
                             volume of each step
    build_profile_chart      wetting saturation along the core at the
                             end of each step, against the analytical
                             equilibrium profile

Style and layout come from utils.plotting, as for every other chart.
"""

import numpy as np
import plotly.graph_objects as go

from utils.plotting import COLOR_AXIS, COLOR_INJ, COLOR_REF, _apply_layout

STEP_COLORS = ["#2DD4BF", "#0EA5E9", "#6366F1", "#A855F7", "#EC4899",
               "#F97316", "#EAB308", "#22C55E", "#14B8A6", "#64748B"]


def _thin(x, y, n_max=3000):
    if len(x) <= n_max:
        return x, y
    idx = np.unique(np.linspace(0, len(x) - 1, n_max).astype(int))
    return x[idx], y[idx]


def build_production_chart(res, measured=None):
    t, p = _thin(res["t_h"], res["prod_ml"])
    traces = [go.Scatter(
        x=t, y=p, mode="lines", line=dict(color=COLOR_INJ, width=2.6),
        name="simulated production",
        hovertemplate="t=%{x:.3f} h<br>produced=%{y:.3f} ml<extra></extra>")]
    t0 = 0.0
    for i, s in enumerate(res["steps"]):
        traces.append(go.Scatter(
            x=[t0, s["t_end_h"]], y=[s["prod_eq_ml"]] * 2, mode="lines",
            line=dict(color=COLOR_REF, width=1.4, dash="dash"),
            name="equilibrium (analytical)", showlegend=(i == 0),
            hovertemplate=(f"{s['rpm']:g} rpm<br>equilibrium "
                           f"{s['prod_eq_ml']:.3f} ml<extra></extra>")))
        t0 = s["t_end_h"]
    if measured is not None:
        traces.append(go.Scatter(
            x=measured[0], y=measured[1], mode="markers",
            marker=dict(color=COLOR_AXIS, size=6), name="measured"))

    fig = go.Figure(traces)
    t0 = 0.0
    for s in res["steps"]:
        fig.add_vline(x=t0, line=dict(color=COLOR_AXIS, width=1, dash="dot"))
        fig.add_annotation(
            x=0.5 * (t0 + s["t_end_h"]), y=1.0, yref="paper",
            yanchor="bottom", showarrow=False,
            text=f"{s['rpm']:g} rpm",
            font=dict(color=COLOR_AXIS, family="Courier New", size=11))
        t0 = s["t_end_h"]
    y_hi = max(float(np.max(res["prod_ml"])),
               max(s["prod_eq_ml"] for s in res["steps"])) * 1.08 or 1.0
    _apply_layout(fig, "Time  [h]", "Produced volume  [ml]",
                  (0.0, float(res["t_h"][-1])), (0.0, y_hi),
                  "Produced volume of the displaced phase",
                  showlegend=True, height=430)
    fig.update_layout(margin=dict(l=80, r=40, t=70, b=70),
                      legend=dict(x=0.98, y=0.04, xanchor="right",
                                  yanchor="bottom"))
    return fig


def build_profile_chart(res, eq_profiles):
    """eq_profiles: list of (r_cm, Sw) analytical profiles, one per step."""
    traces = []
    times = res["profiles_t_h"]
    for i, s in enumerate(res["steps"]):
        c = STEP_COLORS[i % len(STEP_COLORS)]
        j = int(np.argmin(np.abs(times - s["t_end_h"])))
        traces.append(go.Scatter(
            x=res["r_cm"], y=res["profiles_Sw"][j], mode="lines+markers",
            line=dict(color=c, width=2.2), marker=dict(size=4, color=c),
            name=f"{s['rpm']:g} rpm", legendgroup=str(i),
            hovertemplate="r=%{x:.2f} cm<br>Sw=%{y:.4f}<extra></extra>"))
        r_eq, sw_eq = eq_profiles[i]
        traces.append(go.Scatter(
            x=r_eq, y=sw_eq, mode="lines",
            line=dict(color=c, width=1.4, dash="dash"),
            name=f"{s['rpm']:g} rpm, equilibrium", legendgroup=str(i),
            showlegend=False, hoverinfo="skip"))
    fig = go.Figure(traces)
    _apply_layout(fig, "Radius r  [cm]", "Wetting saturation S_w  [-]",
                  (res["r1_cm"], res["r2_cm"]), (0.0, 1.02),
                  "Saturation along the core at the end of each speed "
                  "(dashed: analytical equilibrium)",
                  showlegend=True, height=460)
    fig.update_layout(legend=dict(x=1.01, y=1.0, xanchor="left",
                                  yanchor="top"),
                      margin=dict(l=80, r=150, t=60, b=70))
    for x, lab in ((res["r1_cm"], "inner face"), (res["r2_cm"], "outer face")):
        fig.add_annotation(x=x, y=1.0, yref="paper", yanchor="bottom",
                           showarrow=False, text=lab,
                           font=dict(color=COLOR_AXIS, family="Courier New",
                                     size=11))
    return fig