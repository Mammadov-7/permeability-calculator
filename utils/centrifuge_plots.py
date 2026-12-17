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


def build_production_chart(res, measured=None, start_res=None,
                           sim_name="simulated production"):
    t, p = _thin(res["t_h"], res["prod_ml"])
    traces = []
    if start_res is not None:
        ts, ps = _thin(start_res["t_h"], start_res["prod_ml"])
        traces.append(go.Scatter(
            x=ts, y=ps, mode="lines",
            line=dict(color="#9CA3AF", width=1.6, dash="dot"),
            name="starting guess", hoverinfo="skip"))
    traces.append(go.Scatter(
        x=t, y=p, mode="lines", line=dict(color=COLOR_INJ, width=2.6),
        name=sim_name,
        hovertemplate="t=%{x:.3f} h<br>produced=%{y:.3f} ml<extra></extra>"))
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
            marker=dict(color="#111827", size=5), name="measured"))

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


def build_pc_interpretation_chart(pc1, sw_avg, inlet, fit_curve=None,
                                  true_curve=None, y_log=True,
                                  face="inner"):
    """
    Pc against S_w: the measured averages, the inlet saturations from
    each closed-form method (dict name -> array), the fitted model curve
    and, for simulated data, the true curve.
    """
    sym = {"Hassler-Brunner": ("#FB923C", "diamond"),
           "Forbes": ("#6366F1", "square")}
    traces = []
    if true_curve is not None:
        traces.append(go.Scatter(
            x=true_curve[0], y=true_curve[1], mode="lines",
            line=dict(color=COLOR_REF, width=1.6, dash="dash"),
            name="true Pc curve (simulation input)"))
    if fit_curve is not None:
        traces.append(go.Scatter(
            x=fit_curve[0], y=fit_curve[1], mode="lines",
            line=dict(color=COLOR_INJ, width=2.6), name="model fit"))
    traces.append(go.Scatter(
        x=sw_avg, y=pc1, mode="markers",
        marker=dict(color="#9CA3AF", size=9, symbol="circle-open",
                    line=dict(width=2)),
        name="average S_w (raw, uncorrected)"))
    for name, s in inlet.items():
        c, m = sym.get(name, (COLOR_AXIS, "circle"))
        traces.append(go.Scatter(
            x=s, y=pc1, mode="markers", marker=dict(color=c, size=8,
                                                     symbol=m),
            name=f"S_w at {face} face, {name}",
            hovertemplate="S_w=%{x:.4f}<br>Pc=%{y:.1f} mbar<extra></extra>"))
    fig = go.Figure(traces)
    pc_arr = np.asarray(pc1, dtype=float)
    if y_log:
        pos = pc_arr[pc_arr > 0]
        y_lo = float(pos.min()) / 2.0 if pos.size else 1.0
        y_hi = float(pos.max()) * 2.0 if pos.size else 1e4
    else:
        y_lo, y_hi = float(min(pc_arr.min(), 0.0)) * 1.15, \
            float(max(pc_arr.max(), 0.0)) * 1.15 + 1.0
    _apply_layout(fig, "Wetting saturation S_w  [-]",
                  "Capillary pressure Pc  [mbar]", (0.0, 1.02),
                  (y_lo, y_hi), "Capillary pressure curve from the "
                  "centrifuge", showlegend=True, y_log=y_log, height=470)
    if y_log:
        fig.update_layout(legend=dict(x=0.98, y=0.98, xanchor="right",
                                      yanchor="top"))
    else:
        # negative (imbibition) branch: the curves hug the right side
        # and the zero line at the top, so the bottom left is free
        fig.update_layout(legend=dict(x=0.02, y=0.04, xanchor="left",
                                      yanchor="bottom"))
    return fig


def build_curve_chart(curves, x_title, y_title, title, y_log=False,
                      y_range=None):
    """
    Generic line chart. curves: list of dicts with x, y, name, color,
    dash ("solid"/"dash"/"dot"), width.
    """
    traces = [go.Scatter(
        x=c["x"], y=c["y"], mode="lines", name=c["name"],
        line=dict(color=c.get("color", COLOR_INJ),
                  dash=c.get("dash", "solid"), width=c.get("width", 2.2)))
        for c in curves]
    fig = go.Figure(traces)
    if y_range is None:
        ys = np.concatenate([np.asarray(c["y"], float) for c in curves])
        ys = ys[np.isfinite(ys)]
        if y_log:
            ys = ys[ys > 0]
            y_range = (float(ys.min()) / 1.5, float(ys.max()) * 1.5)
        else:
            lo = min(float(ys.min()), 0.0)
            hi = max(float(ys.max()), 0.0)
            pad = 0.05 * (hi - lo or 1.0)
            y_range = (lo - pad if lo < 0 else 0.0, hi + pad)
    _apply_layout(fig, x_title, y_title, (0.0, 1.02), y_range, title,
                  showlegend=True, y_log=y_log, height=500)
    # Below the plot: inside it, long names such as "kr Oil (light,
    # generic), history match" cover the curves.
    fig.update_layout(legend=dict(orientation="h", x=0.0, y=-0.2,
                                  xanchor="left", yanchor="top"),
                      margin=dict(l=80, r=30, t=60, b=140))
    if not y_log:
        fig.add_hline(y=0.0, line=dict(color=COLOR_AXIS, width=1))
    return fig


def imbibition_pc_range(res, factor=1.5):
    """
    Pc axis for imbibition curve charts: symmetric about zero, out to
    factor x the largest centrifugal Pc of the run. The spontaneous
    branch climbs to thousands of mbar near S_wr and would otherwise
    flatten the negative branch the centrifuge actually measures (the
    Two-Phase page uses the same symmetric linear axis for imbibition).
    """
    m = max((abs(float(s["pc_inlet_mbar"])) for s in res["steps"]),
            default=0.0)
    m = factor * m if m > 0 else 1000.0
    return (-m, m)