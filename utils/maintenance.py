import streamlit as st


def _secret(name, default=None):
    try:
        return st.secrets.get(name, default)
    except Exception:          # no secrets file when running locally
        return default


def maintenance_gate():
    """Show a maintenance notice and stop the page, unless the dev key was given."""
    if not _secret("MAINTENANCE", False):
        return

    dev_key = _secret("DEV_KEY")
    if dev_key and st.query_params.get("dev") == dev_key:
        st.session_state["dev_ok"] = True      # survives sidebar navigation
    if st.session_state.get("dev_ok"):
        return

    st.title("CoreFlood Lab")
    st.info("The interface is currently being updated. "
            "The app will be available again shortly.")
    st.stop()