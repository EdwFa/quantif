"""Streamlit page for inter-center stability."""

import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).parents[1] / "center_ui.py"), run_name="__main__")
