"""Render the numerical figures, leaving the study diagram unchanged."""
from pathlib import Path
import subprocess
import sys

plots = Path(__file__).parent / "plots"
for script in ["study_design", "spectral", "whole", "topology", "forest", "connectivity",
               "nbs", "pain", "qc", "distributions", "sensitivity"]:
    subprocess.run([sys.executable, str(plots / (script + ".py"))], check=True)
