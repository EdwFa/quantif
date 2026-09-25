"""Streamlit page for selective classification."""

import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).parents[1] / "selective_ui.py"), run_name="__main__")
