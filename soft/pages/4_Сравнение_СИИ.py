"""Streamlit page for paired comparison of diagnostic AI systems."""

import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).parents[1] / "comparison_ui.py"), run_name="__main__")
