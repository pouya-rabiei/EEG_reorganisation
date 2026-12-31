"""Run the PRE study in a separate output directory."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

code = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--project", type=Path, default=code.parents[2], help="Directory containing RAW")
parser.add_argument("--from-subjects", type=Path, help="Archive with numbered 02, 03 and 04 directories")
parser.add_argument("--reuse-nulls", action="store_true", help="Check and reuse archived null graph summaries")
parser.add_argument("--output", type=Path, default=code.parent/"reproduction")
parser.add_argument("--resume", action="store_true", help="Resume an existing reproduction, keeping completed subject files")
parser.add_argument("--no-plots", action="store_true")
args = parser.parse_args()
out = args.output.resolve()
if out.exists() and any(out.iterdir()) and not (args.resume and (out/"04_Sensitivity_analyses/config.json").exists() and not (out/"08_GitHub").exists()):
    parser.error("Choose a new output folder. For a partial run, resume individual scripts as in README.md.")
if args.reuse_nulls and not args.from_subjects:
    parser.error("--reuse-nulls requires --from-subjects")

env = dict(os.environ, EEG_PROJECT_ROOT=str(args.project.resolve()), EEG_OUTPUT=str(out), MPLBACKEND="Agg")
env.pop("EEG_INPUT", None)
if args.from_subjects:
    env["EEG_INPUT"] = str(args.from_subjects.resolve())

def run(script, *options):
    print("Starting", script, flush=True)
    subprocess.run([sys.executable, str(code/(script+".py")), *options], env=env, check=True)

if not args.from_subjects:
    run("01_eeg_preprocessing")
    run("02_subject_feature_extraction")
run("03_group_data_preparation")
run("04_group_statistical_comparisons")
run("05_degree_preserving_null_networks", *(["--reuse"] if args.reuse_nulls else []))
run("06_sensitivity_analyses")
run("07_robustness_summary")
run("08_amplifier_sensitivity")
run("09_pain_regression")
if not args.no_plots:
    run("10_brain_surface_rendering")
    run("11_generate_figures")
print("Completed:",out)
