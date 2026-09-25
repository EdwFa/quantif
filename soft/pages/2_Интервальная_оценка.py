"""Streamlit page for interval evaluation."""

import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).parents[1] / "evaluation_ui.py"), run_name="__main__")
