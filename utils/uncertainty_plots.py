"""
Plotly chart builders for the Monte Carlo uncertainty page (Step 3.2).

Style constants and the shared layout helper come from utils.plotting so
the house aesthetic stays in one place.

    build_dp_envelope          dP(t) median with a shaded percentile band
    build_profile_envelope     saturation profile band at one time
    build_histogram            distribution of a scalar outcome

The band charts use a filled area between the lower and upper
percentiles rather than drawing every sample: at 200 samples a spaghetti
plot is unreadable, and the band is what the reader needs — how wide the
range of possible answers is.
"""

import numpy as np
import plotly.graph_objects as go

from utils.plotting import (
    COLOR_INJ, COLOR_DISP, COLOR_REF, COLOR_AXIS,
    AXIS_TITLE_FONT, AXIS_TICK_FONT, _apply_layout,
)

BAND_FILL = "rgba(45, 212, 191, 0.22)"      # teal, translucent
BAND_FILL_ALT = "rgba(251, 146, 60, 0.22)"  # orange, translucent


def _band_traces(x, med, lo, hi, name, line_color, fill_color,
                 x_label="x", y_fmt=".2f"):
    """Upper edge, filled lower edge, then the median line on top."""
    return [
        go.Scatter(
            x=x, y=hi, mode="lines", line=dict(width=0),
            showlegend=False, hoverinfo="skip",
        ),
        go.Scatter(
            x=x, y=lo, mode="lines", line=dict(width=0),
            fill="tonexty", fillcolor=fill_color,
            name=f"{name} (90% interval)",
            hoverinfo="skip",
        ),
        go.Scatter(
            x=x, y=med, mode="lines",
            line=dict(color=line_color, width=2.8),
            name=f"{name} (median)",
            hovertemplate=(f"{x_label}=%{{x:.2f}}"
                           f"<br>%{{y:{y_fmt}}}<extra></extra>"),
        ),
    ]


# -- 1. dP envelope ---------------------------------------------------------
def build_dp_envelope(t_grid, med, lo, hi, lo_pct=5, hi_pct=95):
    """Pressure-drop history with its uncertainty band."""
    fig = go.Figure(_band_traces(
        t_grid, med, lo, hi, "dP", COLOR_INJ, BAND_FILL,
        x_label="t", y_fmt=".2f",
    ))
    y_max = float(np.nanmax(hi)) * 1.10
    _apply_layout(
        fig, "<b>Time [min]</b>", "<b>dP [mbar]</b>",
        (0.0, float(np.nanmax(t_grid))), (0.0, y_max),
        f"Pressure drop — median and {hi_pct - lo_pct}% interval",
        showlegend=True, height=430,
    )
    return fig


# -- 2. Saturation profile envelope -----------------------------------------
def build_profile_envelope(x_cm, med, lo, hi, t_value,
                           lo_pct=5, hi_pct=95):
    """Injected-phase saturation along the core at one time, with band."""
    fig = go.Figure(_band_traces(
        x_cm, med, lo, hi, "S_inj", COLOR_INJ, BAND_FILL,
        x_label="x", y_fmt=".3f",
    ))
    _apply_layout(
        fig, "<b>x [cm]</b>", "<b>S_inj  [-]</b>",
        (0.0, float(np.nanmax(x_cm))), (0.0, 1.0),
        f"Saturation profile at t = {t_value:.2f} min — median and "
        f"{hi_pct - lo_pct}% interval",
        showlegend=True, height=420,
    )
    return fig


# -- 3. Histogram of a scalar outcome ---------------------------------------
def build_histogram(values, title, x_title, unit="",
                    color=COLOR_INJ, lo_pct=5, hi_pct=95,
                    reference=None, reference_label="truth"):
    """
    Distribution of one predicted quantity, with the median drawn solid
    and the percentile bounds dotted. `reference` adds a red line — the
    value the truth parameters give, where that is known.
    """
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    fig = go.Figure()

    if v.size == 0:
        _apply_layout(fig, f"<b>{x_title}</b>", "<b>count</b>",
                      (0.0, 1.0), (0.0, 1.0),
                      f"{title} — no finite values", height=380)
        return fig

    n_bins = int(np.clip(np.sqrt(v.size) * 1.5, 10, 40))
    fig.add_trace(go.Histogram(
        x=v, nbinsx=n_bins,
        marker=dict(color=color, line=dict(color=COLOR_AXIS, width=0.6)),
        opacity=0.85, name="samples",
        hovertemplate=f"%{{x:.3f}} {unit}<br>count %{{y}}<extra></extra>",
    ))

    med = float(np.median(v))
    lo = float(np.percentile(v, lo_pct))
    hi = float(np.percentile(v, hi_pct))
    for xv, dash, label in ((lo, "dot", f"p{lo_pct}"),
                            (med, "solid", "median"),
                            (hi, "dot", f"p{hi_pct}")):
        fig.add_vline(
            x=xv, line=dict(color=COLOR_AXIS, width=1.6, dash=dash),
            annotation_text=f"{label} {xv:.3g}",
            annotation_font=dict(color=COLOR_AXIS,
                                 family="Courier New", size=11),
            annotation_position="top",
        )
    if reference is not None and np.isfinite(reference):
        fig.add_vline(
            x=float(reference),
            line=dict(color=COLOR_REF, width=2.4, dash="dash"),
            annotation_text=f"{reference_label} {float(reference):.3g}",
            annotation_font=dict(color=COLOR_REF,
                                 family="Courier New", size=11),
            annotation_position="bottom",
        )

    pad = (hi - lo) * 0.6 if hi > lo else max(abs(med) * 0.1, 1.0)
    x_lo = min(float(np.min(v)), lo) - pad
    x_hi = max(float(np.max(v)), hi) + pad
    if reference is not None and np.isfinite(reference):
        x_lo = min(x_lo, float(reference) - pad)
        x_hi = max(x_hi, float(reference) + pad)

    counts, _ = np.histogram(v, bins=n_bins)
    _apply_layout(
        fig, f"<b>{x_title}</b>", "<b>count</b>",
        (x_lo, x_hi), (0.0, float(counts.max()) * 1.25),
        title, height=380,
    )
    return fig