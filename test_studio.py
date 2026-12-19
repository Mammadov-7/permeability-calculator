"""Launch from repository root with its Python environment."""
from pathlib import Path
from streamlit.testing.v1 import AppTest
import os
os.environ["CORE_FLOOD_CDN"]="1"
def check(a):
    assert not a.exception,[e.message for e in a.exception]
    print('OK',a.session_state.filtered_state.get("core_L_val"),[x.label for x in a.button][:3],a.session_state.filtered_state.get('_studio_title'),[e.value for e in a.error],flush=True)

if __name__=="__main__":
    a=AppTest.from_file('app.py',default_timeout=90).run()
    check(a)
    a.button(key="run_forward").click().run()
    check(a)
    r=a.session_state["tp_results"]
    assert abs(r["BT_time_min"]-3.482599)<.00001
    a.number_input(key="core_L_val").set_value(12.).run()
    check(a)
    assert a.session_state["tp_inputs"]["core"]["L_cm"]==12 and a.warning
    a.radio(key="process_type").set_value("imbibition").run()
    check(a)
    assert a.session_state['tp_inputs']['injected']['name'].startswith("Brine")
    a.radio(key="process_type").set_value("drainage").run()
    for path in sorted(Path('pages').glob('*.py')):
        a.switch_page(path.as_posix()).run()
        check(a)
        if path.name.startswith("2_"):
            assert a.session_state["tp_inputs"]["core"]["L_cm"]==12
            a.number_input(key="op_ttotal_val").set_value(4.).run()
        if path.name.startswith("3_"):
            a.radio(key="cmp_source").set_value("Generate synthetic (truth known)").run()
            a.multiselect(key="cmp_optimizers").set_value(["Trust-region reflective"])
            a.number_input(key="cmp_ncells").set_value(20)
            a.button(key="cmp_run").click().run()
            check(a)
            assert a.session_state["cmp_runs"][0].get("fit") or a.session_state["cmp_runs"][0].get("sse") is not None
        if path.name.startswith("4_"):
            a.number_input(key="unc_nsamples").set_value(20)
            a.number_input(key="unc_ncells").set_value(20)
            a.button(key="unc_run").click().run()
            check(a)
            assert "unc_mc" in a.session_state
        if path.name.startswith("5_"):
            a.number_input(key="post_steps").set_value(20)
            a.button(key="post_run").click().run()
            check(a)
            assert "post_result" in a.session_state
        if path.name.startswith("7_"):
            a.button(key="cf_run").click().run()
            check(a)
            assert "cf_result" in a.session_state
        if path.name.startswith("1_"):
            next(b for b in a.button if b.label=="Run match").click().run()
            check(a)
        if path.name.startswith("8_") and os.environ.get("TEST_JOINT"):
            a.multiselect(key="jf_modes").set_value(["Joint"])
            a.button(key="jf_run").click().run(timeout=360)
            check(a)
            assert "jf_result" in a.session_state
    from utils.studio import rotor_series
    import pandas as pd
    for times in [[0,1],[0,2],[0,0],[-1,0]]:
        try: rotor_series(pd.DataFrame({"time_h":times,"produced_ml":[0.,1.]}),[{"hours":1}])
        except ValueError: assert times!=[0,1]
        else: assert times==[0,1]
    print("PASS")



