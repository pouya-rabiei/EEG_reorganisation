# Baseline EEG: transitioners versus non-transitioners

This repository contains code only. It analyses the PRE resting EEG session of the paper cohort (29 transitioners, 43 non-transitioners). No healthy controls or POST recordings enter this workflow. Keep participant data, generated results and the parent archive private.

## Run

Use a dedicated environment (study: Python 3.14.6). From this directory:

    python -m pip install -r requirements.txt
    python run.py --project "PATH_TO_EEG_PROJECTS" --output "../new_run"

The project root contains RAW/raw_data_ncbp with BIDS sub-*/ses-pre/eeg recordings (task rest), EEG JSON sidecars including Manufacturer, and demo_ncbp.csv. Required columns: subject, age, sex (1/2), pain, pain_6m, chroncity_class_6m (original spelling; 1 = transitioner, 0 = non-transitioner). Manufacturer is Brain Products or EGI. Identifiers and outcome assignments are read from the study records.

Set SCHAEFER_CENTROIDS to the Schaefer2018_100Parcels_7Networks_order_FSLMNI152_2mm.Centroid_RAS.csv file (ROI Name, R, A, S). Default: Codes beside the project root. MNE fetches fsaverage if not cached; first use may need network access. For the anatomical panels set FSAVERAGE_DIR to the fsaverage directory containing surf/{lh,rh}.inflated, surf/{lh,rh}.sulc and label/{lh,rh}.Schaefer2018_100Parcels_7Networks_order.annot. Use --no-plots to omit rendering. EEG_JOBS sets preprocessing/extraction workers (default 4).

### From the paper archive

If you already have the numbered archive, you can skip raw processing:

    python run.py --from-subjects "PATH_TO_EEG_FINAL" --output ../check_run --reuse-nulls
    python verify.py "PATH_TO_EEG_FINAL" ../check_run

This reads 02_Subject_level (matrices, ROI PSD and FOOOF), 03_Group_level (QC, participant order and pain scores), and 04_Sensitivity_analyses (metadata and amplifier audit). It rebuilds outcomes and reruns statistics. Omit --reuse-nulls to regenerate all random graphs. Reuse requires matching seed, density settings, draws, graph metadata and adjacency arrays. Verify compares numeric tables with the archive, not raw signals or illustration pixels.

Choose a fresh output folder. Default: ../reproduction. For a partial analysis after prepare.py, --resume is only for the same inputs and settings in the same reproduction directory. Individual stages use EEG_PROJECT_ROOT, EEG_OUTPUT and optional EEG_INPUT (archive for saved-subject mode). Do not use Python -O: study checks use assertions.

## Workflow in order

1. **01_preprocessing.py** — BIDS input, bad channels including seeded RANSAC, average reference, ICA/ICLabel, interpolation, amplitude annotations, 5 s epochs with 2.5 s overlap, AutoReject and QC. config.py selects patients with at least 50 epochs after AutoReject and known outcome.
2. **02_features.py** — Schaefer coordinates transformed to MNI305, fsaverage LCMV with data-estimated rank, multitaper PSD, FOOOF fit/peak records, signed AEC (corrected once) and dWPLI. Four frequency bands and 100 parcels.
3. **prepare.py** — assemble participant tables, within/between connectivity for seven networks, whole-brain and six-network topology (Limbic excluded). Independent binary graphs at 10–30% density, primary 20%, normalised AUC.
4. **comparisons.py** — QC, scalar group tests, Pingouin Bayes factors, BH adjustments, between-network wild bootstrap, PSD cluster permutations and NBS. NBS uses vectorised two-sided pooled t statistics and the BCT component-extent convention (5,000 permutations; fraction of maxima at least as large as observed). Primary |t| > 3.0; sensitivity 2.5, 3.5, 4.0. Edge BF values are descriptive, not NBS inference. Run individual parts with e.g. python comparisons.py psd nbs.
5. **nulls.py** — degree-preserving controls, checks and checkpoints. Run python nulls.py --test for small graph tests.
6. **analysis.py** calls inference.py and adjust.py for bootstrap intervals, prior sensitivity, max-T over 357 EEG measures and by domain, wild bootstrap, global connectivity and interactions, influence, covariates and null comparisons. **synthesis.py** joins robustness results and selects efficiency contrasts with BF10 ≥ 3. **amplifier.py** tests device distribution and adjusted differences.
7. **regression.py** — one OLS specification: `pain_6m ~ pain_baseline + age + C(sex) + z`. Each of the five selected efficiency features is standardised separately in its complete cases and entered as z. Pain stays on its original scale. HC3 standard errors, t-based 95% intervals and BH correction across the five EEG coefficients are used. All R² statistics are derived from the same fit. No transition status or interaction term is included.
8. **brain.py** and **render_figures.py** — export the main and supplementary plots, including S8–S11, as PNG and editable-text SVG. Figure 1 is the original vector drawing in plots/Fig1.svg. Figure 4A (heatmap) and 4B (anatomy and forest) are exported separately. Set EEG_FIGURE_DIR for a different figure directory.

Results stay in numbered directories under the output folder. The cohort counts, network schema and five selected outcomes are paper-specific checks, not defaults for an unrelated sample. Review those checks, the metadata mapping and figure layouts before adapting to another cohort.
