"""Streamlit page for sample-size and cost planning."""

import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).parents[1] / "optimization_ui.py"), run_name="__main__")
