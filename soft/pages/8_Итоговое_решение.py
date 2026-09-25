"""Streamlit page for the integrated final decision."""

import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).parents[1] / "final_ui.py"), run_name="__main__")
