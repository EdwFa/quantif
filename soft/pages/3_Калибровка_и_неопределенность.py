"""Streamlit page for probabilistic forecast evaluation."""

import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).parents[1] / "probability_ui.py"), run_name="__main__")
