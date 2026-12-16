"""
Shared Streamlit pieces for showing posterior predictions.

Used by the Posterior page (prediction over the whole record) and the
History Matching page (forecast of a held-out period), so both show the
same charts and tables.
"""

import time

import numpy as np
import pandas as pd
import streamlit as st

from utils.forecast import DEFAULT_DRAWS, interval, kr_bands, \
    posterior_prediction
from utils.forecast_plots import build_kr_band_chart, build_prediction_chart
from utils.plotting import show_chart


def run_prediction(result, label):
    """Run DEFAULT_DRAWS posterior draws forward with a progress card.
    Returns {"pred", "kr"} or None on failure."""
    bar = st.progress(0.0)
    card = st.empty()
    t0 = time.perf_counter()

    def _on(i, n):
        if i == 1 or i % max(1, n // 40) == 0 or i == n:
            left = (time.perf_counter() - t0) / i * (n - i)
            bar.progress(min(i / n, 1.0))
            card.markdown(
                f'<div class="metric-card">simulation <code>{i}</code> of '
                f'<code>{n}</code> · about <code>{int(left)} s</code> left'
                f'</div>', unsafe_allow_html=True)

    try:
        with st.spinner(label):
            pred = posterior_prediction(result, DEFAULT_DRAWS, seed=0,
                                        on_sample=_on)
            kb = kr_bands(pred)
        return {"pred": pred, "kr": kb}
    except Exception as e:
        st.error(f"Failed: {e}")
        return None
    finally:
        bar.empty()
        card.empty()


def show_prediction(stored, prob, forecast_mode=False):
    """
    Chart, breakthrough/recovery table, score table and kr bands.
    forecast_mode labels the rows as history and forecast (History
    Matching page); otherwise as a check of the fit to all data.
    """
    pred, kb = stored["pred"], stored["kr"]
    show_chart(build_prediction_chart(pred), height=500)
    st.caption(
        "Dark band: spread of the simulated curves (parameter uncertainty). "
        "Light band: the same with measurement noise added — where a repeat "
        "measurement would fall 90% of the time; measured points are judged "
        "against this one.")

    rows = []
    sh, sf = pred["score_history"], pred["score_heldout"]
    if forecast_mode or sf:
        pairs = (("Fit to history", sh), ("Forecast (held-out data)", sf))
        heading = "FORECAST QUALITY"
    else:
        pairs = (("All data", sh),)
        heading = "FIT CHECK"
    for label, sc in pairs:
        if sc:
            rows.append({
                "Period": label, "Points": sc["n"],
                "Inside 90% band": f"{sc['coverage'] * 100:.0f}%",
                "CRPS, ensemble [mbar]": sc["crps"],
                "Abs. error, best fit [mbar]": sc["map_mae"]})
    if rows:
        st.markdown(f'<div class="section-label">▌ {heading}</div>',
                    unsafe_allow_html=True)
        st.dataframe(pd.DataFrame(rows), hide_index=True,
                     column_config={c: st.column_config.NumberColumn(
                         format="%.4g") for c in (
                         "CRPS, ensemble [mbar]",
                         "Abs. error, best fit [mbar]")})
        st.caption(
            "Inside 90% band: about 90% means the uncertainty is honest; "
            "much less means it is overconfident. CRPS (continuous ranked "
            "probability score, lower is better) rewards a band that is "
            "centred and narrow; for a single best-fit curve it equals the "
            "absolute error, so the last two columns compare directly.")

    st.markdown('<div class="section-label">▌ PREDICTED OUTCOMES</div>',
                unsafe_allow_html=True)
    bt = interval(pred["bt_time"])
    rf = interval(pred["rf_final"] * 100.0)
    n_bt = int(np.sum(np.isfinite(pred["bt_time"])))
    st.dataframe(pd.DataFrame([
        {"Quantity": "Breakthrough time [min]", "Median": bt[0],
         "5%": bt[1], "95%": bt[2],
         "Note": (f"{n_bt} of {pred['n_ok']} models break through"
                  if n_bt < pred["n_ok"] else "")},
        {"Quantity": "Recovery at end [% of displaced phase]",
         "Median": rf[0], "5%": rf[1], "95%": rf[2], "Note": ""},
    ]), hide_index=True,
        column_config={c: st.column_config.NumberColumn(format="%.4g")
                       for c in ("Median", "5%", "95%")})
    if pred["n_failed"]:
        st.caption(f"{pred['n_failed']} models failed in the simulator and "
                   f"were left out.")

    show_chart(build_kr_band_chart(kb, prob.inp["injected"]["name"],
                                   prob.inp["displaced"]["name"]),
               height=460)