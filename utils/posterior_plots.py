"""
Plotly chart builders for the Posterior page (Step 3.3).

    build_corner    every pair of parameters against each other, with each
                    parameter's own distribution on the diagonal — shows
                    the trade-offs (e.g. kr_inj_max against n_disp)
    build_traces    each walker's path through every parameter, with the
                    burn-in marked — the visual convergence check

Colours and fonts come from utils.plotting so the house style stays in
one place. These are multi-panel figures, so axes are styled here
directly instead of through _apply_layout, which styles one pair of axes.
"""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from utils.plotting import (
    COLOR_INJ, COLOR_REF, COLOR_AXIS, AXIS_TITLE_FONT, AXIS_TICK_FONT,
)

GRID_COLOR = "#D1D5DB"
FONT_FAMILY = "Courier New"


def _style_axes(fig):
    fig.update_xaxes(tickfont=AXIS_TICK_FONT, gridcolor=GRID_COLOR,
                     linecolor=COLOR_AXIS, zerolinecolor=GRID_COLOR,
                     title_font=AXIS_TITLE_FONT)
    fig.update_yaxes(tickfont=AXIS_TICK_FONT, gridcolor=GRID_COLOR,
                     linecolor=COLOR_AXIS, zerolinecolor=GRID_COLOR,
                     title_font=AXIS_TITLE_FONT)


def _base_layout(fig, title, height):
    fig.update_layout(
        title=dict(text=title, font=dict(family=FONT_FAMILY, size=14,
                                         color=COLOR_AXIS)),
        plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF",
        font=dict(family=FONT_FAMILY, color=COLOR_AXIS),
        height=height, showlegend=False,
        margin=dict(l=70, r=30, t=60, b=60),
    )


# -- Corner plot ----------------------------------------------------------------
def build_corner(samples, names, truth=None, max_points=2500, seed=0):
    """
    samples : (n_samples, n_params) in display units.
    truth   : dict name -> value, or None. Drawn as red dashed lines.
    """
    samples = np.asarray(samples, dtype=float)
    n = samples.shape[1]
    if samples.shape[0] > max_points:
        idx = np.random.default_rng(seed).choice(samples.shape[0],
                                                 max_points, replace=False)
        pts = samples[idx]
    else:
        pts = samples

    fig = make_subplots(rows=n, cols=n, horizontal_spacing=0.03,
                        vertical_spacing=0.03)
    truth = truth or {}
    for i in range(n):            # row
        for j in range(n):        # column
            r, c = i + 1, j + 1
            if j > i:
                fig.update_xaxes(visible=False, row=r, col=c)
                fig.update_yaxes(visible=False, row=r, col=c)
                continue
            if i == j:
                fig.add_trace(go.Histogram(
                    x=samples[:, j], nbinsx=40,
                    marker=dict(color=COLOR_INJ,
                                line=dict(color=COLOR_AXIS, width=0.4)),
                    opacity=0.85,
                    hovertemplate=f"{names[j]}=%{{x:.4g}}<br>count "
                                  f"%{{y}}<extra></extra>"),
                    row=r, col=c)
                for q, dash in ((5, "dot"), (50, "solid"), (95, "dot")):
                    fig.add_vline(x=float(np.percentile(samples[:, j], q)),
                                  line=dict(color=COLOR_AXIS, width=1.2,
                                            dash=dash), row=r, col=c)
                fig.update_yaxes(showticklabels=False, row=r, col=c)
            else:
                fig.add_trace(go.Scattergl(
                    x=pts[:, j], y=pts[:, i], mode="markers",
                    marker=dict(size=3, color=COLOR_INJ, opacity=0.35),
                    hovertemplate=(f"{names[j]}=%{{x:.4g}}<br>"
                                   f"{names[i]}=%{{y:.4g}}<extra></extra>")),
                    row=r, col=c)
                if names[i] in truth:
                    fig.add_hline(y=float(truth[names[i]]),
                                  line=dict(color=COLOR_REF, width=1.4,
                                            dash="dash"), row=r, col=c)
                if c > 1:
                    fig.update_yaxes(showticklabels=False, row=r, col=c)
            if names[j] in truth:
                fig.add_vline(x=float(truth[names[j]]),
                              line=dict(color=COLOR_REF, width=1.6,
                                        dash="dash"), row=r, col=c)
            if i == n - 1:
                fig.update_xaxes(title_text=f"<b>{names[j]}</b>",
                                 row=r, col=c)
            else:
                fig.update_xaxes(showticklabels=False, row=r, col=c)
            if j == 0 and i > 0:
                fig.update_yaxes(title_text=f"<b>{names[i]}</b>",
                                 row=r, col=c)
    _style_axes(fig)
    _base_layout(fig, "Posterior — every pair of parameters "
                      "(red dashed = truth; dotted = 90% interval)",
                 height=max(520, 190 * n))
    return fig


# -- Trace plot -----------------------------------------------------------------
def build_traces(chain, names, burn, max_walkers=32):
    """
    chain : (n_steps, n_walkers, n_params) in display units.
    burn  : steps discarded as burn-in, marked with a vertical line.
    """
    chain = np.asarray(chain, dtype=float)
    n_steps, n_walkers, n = chain.shape
    steps = np.arange(1, n_steps + 1)
    fig = make_subplots(rows=n, cols=1, shared_xaxes=True,
                        vertical_spacing=0.03)
    for k in range(n):
        for w in range(min(n_walkers, max_walkers)):
            fig.add_trace(go.Scattergl(
                x=steps, y=chain[:, w, k], mode="lines",
                line=dict(color=COLOR_INJ, width=0.7), opacity=0.35,
                hoverinfo="skip"), row=k + 1, col=1)
        if burn > 0:
            fig.add_vline(x=burn, line=dict(color=COLOR_REF, width=1.4,
                                            dash="dash"), row=k + 1, col=1)
        fig.update_yaxes(title_text=f"<b>{names[k]}</b>", row=k + 1, col=1)
    fig.update_xaxes(title_text="<b>step</b>", row=n, col=1)
    _style_axes(fig)
    _base_layout(fig, "Walker paths (red dashed = end of burn-in)",
                 height=max(420, 150 * n))
    return fig