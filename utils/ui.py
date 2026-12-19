from pathlib import Path
from html import escape
import streamlit as st

def inject_shared_css():
    st.markdown("<style>"+Path(__file__).with_name("studio.css").read_text(encoding="utf-8")+"</style>",unsafe_allow_html=True)

groups = {
    "Experiments": [
        ("2_TwoPhase", "Two-phase flow", "water_drop", "TwoPhase"),
        ("1_SinglePhase", "Absolute permeability", "straighten", "SinglePhase"),
        ("7_Centrifuge", "Centrifuge", "cyclone", "Centrifuge")],
    "Interpretation": [
        ("3_Comparison", "Compare optimizers", "compare_arrows", "Comparison"),
        ("6_History_Matching", "History matching", "timeline", "History_Matching"),
        ("8_Joint_Fit", "Joint fit", "join_inner", "Joint_Fit")],
    "Uncertainty": [
        ("4_Uncertainty", "Monte Carlo", "scatter_plot", "Uncertainty"),
        ("5_Posterior", "Posterior sampling", "analytics", "Posterior")]}


def configure_workspace():
    """Load the same navigation and theme for both the homepage and direct tool URLs."""
    st.set_page_config(page_title="CoreFlood Lab", layout="wide",
                       initial_sidebar_state="expanded",page_icon=":material/layers:")
    inject_shared_css()
    page_dir = Path(__file__).resolve().parents[1] / "pages"
    sections = {
        group: [
            st.Page(
                page_dir / f"{script}.py", title=title, icon=f":material/{icon}:",
                url_path="Home" if script == "2_TwoPhase" else route,
                default=script == "2_TwoPhase",
            )
            for script, title, icon, route in rows
        ]
        for group, rows in groups.items()
    }
    # A URL alias keeps the original ResEng TwoPhase link working.
    def legacy():
        st.switch_page(sections["Experiments"][0])
    pages = [p for group in sections.values() for p in group]
    page = st.navigation(pages+[st.Page(legacy,title="Open workspace",url_path="TwoPhase")],position="hidden")
    # Retain the two-phase setup across visits. Buttons and uploaders are ephemeral.
    for key in (st.session_state.to_dict() if page.title!="Two-phase flow" else []):
        if key in st.session_state.get("_studio_fields",[]) and isinstance(st.session_state[key],(int,float,str,bool)):
            st.session_state[key]=st.session_state[key]
    with st.sidebar:
        st.html("""<div class="brand"><i></i><div>CoreFlood <b>Lab</b><small>SCAL WORKSPACE</small></div></div>""")
        for group, items in sections.items():
            st.html(f'<div class="navlabel">{group}</div>')
            for link in items:
                st.page_link(link, use_container_width=True)
        st.html('<div class="footnote">Research build &nbsp; / &nbsp; 01<br>Session storage · Export before reload</div>')
    st.session_state["_studio_title"] = page.title
    return page


def render_header(title):
    # On a cold start Streamlit can run a pages/ script before app.py.
    # Register the workspace here as well, without re-running the active page.
    if "_studio_title" not in st.session_state and getattr(st.context, "url", None):
        configure_workspace()
        if st.session_state.get("_studio_title") == "Open workspace":
            st.session_state["_studio_title"] = "Two-phase flow"
    title=st.session_state.get("_studio_title",title.split(" — ")[-1])
    group={"History matching":"Interpretation","Joint fit":"Interpretation","Compare optimizers":"Interpretation",
        "Monte Carlo":"Uncertainty","Posterior sampling":"Uncertainty"}.get(title,"Experiments")
    st.html(f'<div class="eyebrow">{group} &nbsp; / &nbsp; CoreFlood Lab</div><div class="heading" role="heading" aria-level="1">{escape(title)}</div>')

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