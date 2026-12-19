"""
Charts for the Joint Fit page (Phase 4, Step 4.4).

    build_uncertainty_chart   relative 1-sigma uncertainty of every
                              parameter, one bar per fit (log scale)
    build_dp_chart            core-flood pressure drop: data and fit
"""

import numpy as np
import plotly.graph_objects as go

from utils.plotting import COLOR_AXIS, COLOR_INJ, _apply_layout

MODE_COLORS = {"Core flood only": "#F97316", "Centrifuge only": "#6366F1",
               "Joint": "#00786f"}


def build_uncertainty_chart(fits, keys, labels, bounds=None):
    """
    fits: {mode: fit dict}. Bars of 100 * sigma / |value| per key; no
    bar where the parameter is fixed or sits on a bound (bounds: {key:
    (lo, hi)}), since the linearised sigma means nothing there.
    """
    def at_bound(k, v):
        if not bounds or k not in bounds:
            return False
        lo, hi = bounds[k]
        return min(v - lo, hi - v) < 0.005 * (hi - lo)

    traces = []
    for mode, f in fits.items():
        y = []
        for k in keys:
            if k in f["params"] and abs(f["params"][k]) > 0 \
                    and not at_bound(k, f["params"][k]):
                y.append(100.0 * f["std"][k] / abs(f["params"][k]))
            else:
                y.append(None)
        traces.append(go.Bar(x=labels, y=y, name=mode,
                             marker_color=MODE_COLORS.get(mode, COLOR_AXIS),
                             hovertemplate="%{x}<br>±%{y:.3g}%<extra>"
                                           + mode + "</extra>"))
    vals = [v for t in traces for v in t.y if v]
    lo = max(min(vals) / 3.0, 1e-3) if vals else 0.01
    hi = max(vals) * 3.0 if vals else 100.0
    fig = go.Figure(traces)
    _apply_layout(fig, "", "1σ uncertainty  [% of value]",
                  (-0.5, len(labels) - 0.5),
                  (lo, hi), "How well each fit pins down each parameter "
                  "(lower is better; no bar: fixed or at a bound)",
                  showlegend=True, y_log=True, height=440)
    fig.update_layout(barmode="group",
                      legend=dict(x=0.98, y=0.98, xanchor="right",
                                  yanchor="top"),
                      margin=dict(l=140, r=40, t=60, b=140))
    fig.update_xaxes(tickangle=-25)
    return fig


def build_dp_chart(t_min, dp_meas, t_sim, dp_sim, label="joint fit"):
    fig = go.Figure([
        go.Scatter(x=t_min, y=dp_meas, mode="markers",
                   marker=dict(color="#111827", size=5), name="measured"),
        go.Scatter(x=t_sim, y=dp_sim, mode="lines",
                   line=dict(color=COLOR_INJ, width=2.6), name=label),
    ])
    y_hi = float(np.nanmax(np.concatenate([dp_meas, dp_sim]))) * 1.08
    _apply_layout(fig, "Time  [min]", "Pressure drop ΔP  [mbar]",
                  (0.0, float(max(np.max(t_min), np.max(t_sim)))),
                  (0.0, y_hi), "Core flood: pressure drop",
                  showlegend=True, height=400)
    fig.update_layout(legend=dict(x=0.98, y=0.98, xanchor="right",
                                  yanchor="top"))
    return fig