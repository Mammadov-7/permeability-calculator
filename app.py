"""Streamlit entry point. Run from the repository root."""
from utils.maintenance import maintenance_gate
from utils.ui import configure_workspace

maintenance_gate()
page = configure_workspace()
page.run()
