# Baseline EEG: transitioners versus non-transitioners

This repository contains code only. It analyses the PRE resting EEG session of the paper cohort (29 transitioners, 43 non-transitioners). No healthy controls or POST recordings enter this workflow. Keep participant data, generated results and the parent archive private.

## Run

The study used Python 3.14.6. In a dedicated environment, run these commands from the repository root.

    python -m pip install -r requirements.txt
    python run_pipeline.py --project "PATH_TO_EEG_PROJECTS" --output "../new_run"

The project root contains RAW/raw_data_ncbp with BIDS sub-*/ses-pre/eeg recordings (task rest), EEG JSON sidecars including Manufacturer, and demo_ncbp.csv. Required columns: subject, age, sex (1/2), pain, pain_6m, chroncity_class_6m (original spelling; 1 = transitioner, 0 = non-transitioner). Manufacturer is Brain Products or EGI. Identifiers and outcome assignments are read from the study records.

Set SCHAEFER_CENTROIDS to the Schaefer2018_100Parcels_7Networks_order_FSLMNI152_2mm.Centroid_RAS.csv file (ROI Name, R, A, S). Default: Codes beside the project root. MNE fetches fsaverage if not cached; first use may need network access. For the anatomical panels set FSAVERAGE_DIR to the fsaverage directory containing surf/{lh,rh}.inflated, surf/{lh,rh}.sulc and label/{lh,rh}.Schaefer2018_100Parcels_7Networks_order.annot. Use --no-plots to omit rendering. EEG_JOBS sets preprocessing/extraction workers (default 4).

### From the paper archive

Use the numbered archive to start at step 03 and reuse the saved subject features.

    python run_pipeline.py --from-subjects "PATH_TO_EEG_FINAL" --output ../check_run

This reads 02_Subject_level (matrices, ROI PSD and FOOOF), 03_Group_level (QC, participant order and pain scores), and 04_Sensitivity_analyses (metadata and amplifier audit). It rebuilds outcomes and reruns statistics.

Choose a fresh output folder. The default is `../reproduction`. After step 03, use `--resume` only with the same inputs, settings and output directory. Individual stages read `EEG_PROJECT_ROOT`, `EEG_OUTPUT` and optionally `EEG_INPUT` for an archive. Keep Python assertions enabled because they check study assumptions.

## Workflow in order

`run_pipeline.py` runs the numbered scripts below. Use `--from-subjects` to skip steps 01 and 02, or `--no-plots` to skip steps 09 and 10.

| Script | Purpose |
| --- | --- |
| [01_eeg_preprocessing.py](01_eeg_preprocessing.py) | Clean BIDS recordings using seeded RANSAC, average reference, ICA/ICLabel, interpolation, amplitude annotations and AutoReject. Check 5 s epochs with 2.5 s overlap. |
| [02_subject_feature_extraction.py](02_subject_feature_extraction.py) | Estimate source activity with fsaverage LCMV, data-estimated rank and Schaefer coordinates transformed to MNI305. Compute multitaper PSD, FOOOF fits, signed AEC and dWPLI across 100 parcels and four bands. |
| [03_group_data_preparation.py](03_group_data_preparation.py) | Assemble participant data, connectivity for seven networks, whole-brain topology and topology for six networks excluding Limbic. Threshold each graph independently at 10–30% density and calculate normalised AUC. The primary density is 20%. |
| [04_group_statistical_comparisons.py](04_group_statistical_comparisons.py) | Compare QC measures and EEG outcomes using Bayes factors, BH adjustments, between-network wild bootstrap, PSD cluster permutations and NBS. |
| [05_sensitivity_analyses.py](05_sensitivity_analyses.py) | Calculate bootstrap intervals, prior sensitivity, max-T across 357 measures and by domain, wild bootstrap, global connectivity and interactions, influence and covariate adjustments. |
| [06_robustness_summary.py](06_robustness_summary.py) | Combine sensitivity results and select within-network efficiency contrasts with BF10 ≥ 3. |
| [07_amplifier_sensitivity.py](07_amplifier_sensitivity.py) | Compare device distributions and estimate amplifier-adjusted group differences. |
| [08_pain_regression.py](08_pain_regression.py) | Fit an adjusted six-month pain model separately for each of the five selected measures. |
| [09_brain_surface_rendering.py](09_brain_surface_rendering.py) | Render four fsaverage views per selected efficiency contrast in `Main/Fig4_surfaces/` under the figure directory. |
| [10_generate_figures.py](10_generate_figures.py) | Export the main and supplementary figures using the scripts in [plots/](plots/). |

### Analysis details

- `config.py` selects participants with a known outcome and at least 50 retained epochs. Shared statistical functions live in [utils/](utils/).
- NBS uses two-sided pooled t statistics and component extent with 5,000 permutations. The component probability is the fraction of maxima at least as large as observed. The primary absolute t threshold is 3.0, with sensitivity thresholds of 2.5, 3.5 and 4.0. Edge Bayes factors are descriptive. To run only PSD and NBS after step 03, use `python 04_group_statistical_comparisons.py psd nbs` with the same environment variables.
- Step 08 fits `pain_6m ~ pain_baseline + age + C(sex) + z` by OLS. Each efficiency measure is standardised separately within its complete cases. Pain stays on its original scale. The model uses HC3 standard errors, t-based 95% intervals and BH correction across five EEG coefficients. All R² statistics come from the same fit. The model excludes transition status and interaction terms.
- Step 10 exports figures 2–6 and S1–S11 as PNG and editable-text SVG. Set `EEG_FIGURE_DIR` to change the destination for both steps 09 and 10.

### Figure 4: within-network topology

Panel A is AEC and panel B is dWPLI in both outputs. Run these commands with `EEG_OUTPUT` set to the completed study directory:

    python plots/fig04_topology_heatmaps.py
    python 09_brain_surface_rendering.py
    python plots/fig04_topology_brain_maps.py

The heatmaps show clustering and efficiency at 20% density for six networks. Colour represents Hedges’ g (transitioners minus non-transitioners); numbers are BF₁₀. Black outlines mark BF₁₀ ≥ 3. The brain maps show only efficiency contrasts meeting that threshold. Each network has one effect size, not a separate estimate per parcel. Views are left lateral, left medial, right medial and right lateral. The two outputs are independent; no forest plot or assembly script is required.

Results stay in numbered directories under the output folder. The cohort counts, network schema and five selected outcomes are paper-specific checks, not defaults for an unrelated sample. Review those checks, the metadata mapping and figure layouts before adapting to another cohort.
