"""Streamlit entry point. Run from the repository root."""
import streamlit as st
from utils.maintenance import maintenance_gate
from utils.ui import inject_shared_css

st.set_page_config(page_title="CoreFlood Lab", layout="wide",
                   initial_sidebar_state="expanded",page_icon=":material/layers:")
maintenance_gate()
inject_shared_css()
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
sections = {g:[st.Page("pages/"+p+".py", title=t, icon=f":material/{i}:",url_path=("Home" if p=="2_TwoPhase" else u),
                       default=p=="2_TwoPhase") for p,t,i,u in rows] for g,rows in groups.items()}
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
    st.markdown("""<div class="brand"><i></i><div>CoreFlood <b>Lab</b><small>SCAL WORKSPACE</small></div></div>""",unsafe_allow_html=True)
    for group, items in sections.items():
        st.markdown(f'<div class="navlabel">{group}</div>',unsafe_allow_html=True)
        for link in items:
            st.page_link(link, use_container_width=True)
    st.markdown('<div class="footnote">Research build &nbsp; / &nbsp; 01<br>Session storage · Export before reload</div>',unsafe_allow_html=True)
st.session_state["_studio_title"]=page.title
page.run()

