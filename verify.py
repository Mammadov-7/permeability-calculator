from calculators.absolute_perm import match_permeability
from utils.eos import IncompressibleEOS
from utils.twophase_solver import run_forward
from streamlit.testing.v1 import AppTest
import numpy as np
from copy import deepcopy
k,t,p,n = match_permeability(6,11.4,.25,1,IncompressibleEOS(),293.15,1,1,60,1040)
exact=1e-6/60*.001*.06/(11.4e-4*104000)/9.869233e-16
print("Darcy", exact, "numerical",k,k/exact, "fixed duration",match_permeability(6,11.4,.25,1,IncompressibleEOS(),293.15,1,1,1,1040,.3)[1][-1])
face=match_permeability(6,11.4,.25,1,IncompressibleEOS(),293.15,1,1,60,1040,inlet_face=True)[0]
print('inlet face',face)
assert abs(face/exact-1)<1e-5 and abs(k/exact-.975)<1e-5
assert np.isclose(match_permeability(6,11.4,.25,1,IncompressibleEOS(),293.15,1,1,1,1040,.3)[1][-1],1.)
a=AppTest.from_file('pages/2_TwoPhase.py',default_timeout=70).run()
assert not a.exception
x=deepcopy(a.session_state['tp_inputs'])
from utils.studio import viewer_html,validate_record
for t in [[-1.,0.],[0,61.]]:
    try: validate_record(t,[1,2],x,False)
    except ValueError: pass
    else: raise AssertionError("Out-of-range record accepted")
print(x)
for N in [40,100,200]:
    x['numerical']['N_cells']=N
    r=run_forward(x)
    print(N,r['PV_ml'],r['BT_time_min'],r['dP_mbar'][[0,-1]],r['n_steps'])
    assert np.isfinite(r['dP_mbar']).all()
    assert np.isclose(r['t_min'][-1],x['operating']['t_total_min'])
    assert np.allclose(r['PVI'],r['t_min']*x['operating']['q_ml_min']/r['PV_ml'])
    assert r['S_inj_profiles'].min()>=x['S_inj_r'] and r['S_inj_profiles'].max()<=1-x['S_disp_r']


    if N==100:
        from pathlib import Path
        import json
        Path("example.json").write_text(json.dumps(x,indent=2),encoding="utf8")
        Path("viewer_example.html").write_text(viewer_html(x,r),encoding="utf8")
        assert np.isclose(r['BT_time_min'],3.482599)
print("PASS")
