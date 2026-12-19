"""Lightweight linked viewer. All physical values come from the Python model."""
from pathlib import Path
import json
import streamlit as st
from utils.twophase import kr_curves

def viewer_html(inputs,results=None):
    data=dict(inputs,curves=kr_curves(inputs),result=None)
    if results is not None:
        data['result']={k:results[k] for k in ('t_min','dP_mbar','S_inj_profiles','x_cm','BT_time_min','PVI')}
    payload=json.dumps(data,default=lambda a:a.tolist(),allow_nan=False).replace("<",r"\u003c")
    return Path(__file__).with_name('viewer.html').read_text(encoding="utf-8").replace('__DATA__',payload)

def viewer(inputs,results):
    doc=viewer_html(inputs,results)
    if hasattr(st,'iframe'):
        st.iframe(doc,height=665)
    else:
        import streamlit.components.v1 as component
        component.html(doc,height=665,scrolling=True)

def validate_record(t,dp,inputs,same):
    if same or len(t)<2:
        raise ValueError("Select distinct columns with at least two valid readings.")
    if min(t)<0 or max(t)>inputs["operating"]["t_total_min"]+1e-8:
        raise ValueError("Times outside the simulation window. Check units and total duration.")
    if len(set(t))<2:
        raise ValueError("At least two distinct times are needed.")

def parameter_label(key):
    return {"n_inj":"Injected exponent n","n_disp":"Displaced exponent n",
            "kr_inj_max":"Injected endpoint kᵣ","kr_disp_max":"Displaced endpoint kᵣ"}.get(
                key,key.replace('_inj',' · injected').replace('_disp',' · displaced'))


def rotor_series(table,schedule):
    import numpy as np
    times=table["time_h"].to_numpy(float)
    produced=table["produced_ml"].to_numpy(float)
    end=sum(row["hours"] for row in schedule)
    if times.size<2 or not (np.isfinite(times).all() and np.isfinite(produced).all()):
        raise ValueError("Provide at least two finite measurements.")
    if times[0]<0 or (np.diff(times)<=0).any() or times[-1]>end+1e-6:
        raise ValueError("Times must be increasing from zero or later and within the rotor schedule.")
    if times[-1]<end-1e-6 or times[0]>schedule[0]["hours"]:
        raise ValueError("Cover all speed-step endpoints, including the final time, for equilibrium initialization.")
    return times,produced
