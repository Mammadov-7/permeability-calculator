from pathlib import Path
from html import escape
import streamlit as st

def inject_shared_css():
    st.markdown("<style>"+Path(__file__).with_name("studio.css").read_text(encoding="utf-8")+"</style>",unsafe_allow_html=True)

def render_header(title):
    title=st.session_state.get("_studio_title",title.split(" — ")[-1])
    group={"History matching":"Interpretation","Joint fit":"Interpretation","Compare optimizers":"Interpretation",
        "Monte Carlo":"Uncertainty","Posterior sampling":"Uncertainty"}.get(title,"Experiments")
    st.markdown(f'<div class="eyebrow">{group} &nbsp; / &nbsp; CoreFlood Lab</div><div class="heading" role="heading" aria-level="1">{escape(title)}</div>',unsafe_allow_html=True)

def input_row(label, default, units, key_prefix, fmt="%g",
              default_unit=None, help=None):
    """
    Render a row with (label, number input, unit selector).

    Returns (value, unit_string). Caller is responsible for converting
    `value` using the unit and its base table.
    """
    c1, c2, c3 = st.columns([1.2, 1.5, 1])
    with c1:
        st.markdown(f'<div class="row-label">{label}</div>',
                    unsafe_allow_html=True)
    with c2:
        v = st.number_input(
            label, value=float(default), key=f"{key_prefix}_val",
            label_visibility="collapsed", format=fmt, help=help,
        )
    with c3:
        ulist = list(units.keys())
        idx = ulist.index(default_unit) if default_unit in ulist else 0
        u = st.selectbox(
            label, ulist, index=idx, key=f"{key_prefix}_unit",
            label_visibility="collapsed",
        )
    return v, u


def dim_row(label, default, key_prefix, fmt="%g",
            min_value=None, max_value=None, step=None, help=None):
    """
    Render a row with (label, number input). No unit selector — used for
    dimensionless quantities (Corey exponents, ratios, integer counts).
    """
    c1, c2 = st.columns([1.2, 2.5])
    with c1:
        st.markdown(f'<div class="row-label">{label}</div>',
                    unsafe_allow_html=True)
    with c2:
        kwargs = dict(
            value=float(default), key=f"{key_prefix}_val",
            label_visibility="collapsed", format=fmt, help=help,
        )
        if min_value is not None: kwargs["min_value"] = float(min_value)
        if max_value is not None: kwargs["max_value"] = float(max_value)
        if step is not None:      kwargs["step"] = float(step)
        return st.number_input(label, **kwargs)


def injection_rate_row(label, default, vol_units, time_units, key_prefix,
                       default_vol="ml", default_time="min"):
    """
    Render a row with (label, number, volume-unit, time-unit) — for an
    injection rate expressed as volume/time.

    Returns (value, volume_unit, time_unit).
    """
    c1, c2, c3, c4 = st.columns([1.2, 1.5, 0.75, 0.75])
    with c1:
        st.markdown(f'<div class="row-label">{label}</div>',
                    unsafe_allow_html=True)
    with c2:
        v = st.number_input(
            label, value=float(default), key=f"{key_prefix}_val",
            label_visibility="collapsed", format="%g",
        )
    with c3:
        vlist = list(vol_units.keys())
        vidx = vlist.index(default_vol) if default_vol in vlist else 0
        vu = st.selectbox(
            "vol", vlist, index=vidx, key=f"{key_prefix}_vol",
            label_visibility="collapsed",
        )
    with c4:
        tlist = list(time_units.keys())
        tidx = tlist.index(default_time) if default_time in tlist else 0
        tu = st.selectbox(
            "per", tlist, index=tidx, key=f"{key_prefix}_time",
            label_visibility="collapsed",
        )
    return v, vu, tu