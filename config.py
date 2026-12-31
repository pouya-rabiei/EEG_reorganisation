"""Paths for an isolated PRE run. No subject records belong in the repository."""
import os
from pathlib import Path
import pandas as pd

CODE = Path(__file__).resolve().parent
basepath = Path(os.getenv("EEG_PROJECT_ROOT", CODE.parents[2])).resolve()
ROOT = Path(os.getenv("EEG_OUTPUT", CODE.parent/"reproduction")).resolve()
ARCHIVE = Path(os.environ["EEG_INPUT"]).resolve() if os.getenv("EEG_INPUT") else None
if ROOT == CODE.parent or ROOT == ARCHIVE or ROOT == CODE:
    raise ValueError("Use a separate output directory")
PREPROCESS_DIR = ROOT/"01_Preprocessing"
SOURCE_DIR = (ARCHIVE or ROOT)/"02_Subject_level"
PRE = ROOT/"03_Group_level"
S = ROOT/"04_Sensitivity_analyses"
RAW = basepath/"RAW"/"raw_data_ncbp"
N_JOBS = int(os.getenv("EEG_JOBS", "4"))
OVERWRITE = False
MIN_EPOCHS = 50
EPOCH_DURATION, EPOCH_OVERLAP = 5., 2.5
RANGE = (1.,45.)
centroid_file = Path(
    os.environ.get(
        "SCHAEFER_CENTROIDS",
        basepath.parent
        / "Codes"
        / "Schaefer2018_100Parcels_7Networks_order_FSLMNI152_2mm.Centroid_RAS.csv",
    )
)
freq_bands = {
    "Theta": [4.0, 7.9],
    "Alpha": [8.0, 12.9],
    "Beta": [13.0, 29.9],
    "Gamma": [30.0, 45.0],
}
con_types = ["aec", "dwpli"]
NETWORK_ORDER = [
    "Vis",
    "SomMot",
    "DorsAttn",
    "SalVentAttn",
    "Limbic",
    "Cont",
    "Default",
]

def load_parcels():
    return pd.read_csv(centroid_file)

def load_subject_info():
    qc = pd.read_csv(PREPROCESS_DIR/"process_stats_ncbp.csv")
    demo = pd.read_csv(RAW/"demo_ncbp.csv", usecols=["subject","age","sex","chroncity_class_6m","pain","pain_6m"])
    demo["subject"] = demo.subject.str.strip()
    info = demo.dropna(subset=["subject"]).merge(qc[["subject","n_epochs_after_autoreject"]],validate="1:1")
    info["analysis_group"] = info.chroncity_class_6m.map({0:"NCBP_nontrans",1:"NCBP_trans"})
    info["group"] = "ncbp"
    info["sample_id"] = "ncbp_" + info.subject
    return info[info.n_epochs_after_autoreject.ge(MIN_EPOCHS) & info.analysis_group.notna()].copy()
