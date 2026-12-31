"""Export the manuscript and supplementary figures in order."""
from pathlib import Path
import subprocess
import sys

plots = Path(__file__).parent / "plots"
figures = [
    "fig01_study_design.py",
    "fig02_spectral_activity.py",
    "fig03_whole_brain_topology.py",
    "fig04a_network_topology.py",
    "fig04b_degree_adjusted_efficiency.py",
    "fig05_connectivity.py",
    "fig06_network_based_statistic.py",
    "fig_s01_s02_pain_and_preprocessing.py",
    "fig_s03_s06_distributions.py",
    "fig_s07_pain_regression.py",
    "fig_s08_s11_sensitivity.py",
]

for filename in figures:
    subprocess.run([sys.executable, str(plots / filename)], check=True)
