"""Small reproducibility checks using synthetic data only."""

import ast
import importlib
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import statsmodels.api as sm

import config
from freedman_lane import FreedmanLaneT

ROOT = Path(__file__).resolve().parents[1]
features = importlib.import_module("Scripts.03_subject_features")
between = importlib.import_module("Scripts.14_between_network_connectivity_statistics")


class PipelineTests(unittest.TestCase):
    def test_scripts_parse_and_do_not_gate_contrasts(self):
        paths = list((ROOT / "Scripts").glob("*.py")) + [ROOT / "plotting_utils.py"]
        self.assertEqual(len(paths), 19)
        for path in paths:
            source = path.read_text(encoding="utf-8-sig")
            ast.parse(source, filename=str(path))
            self.assertNotIn("passes_interaction_gate", source)
        self.assertEqual(config.N_RESAMPLES, 5000)
        self.assertEqual(config.SEED, 42)
        self.assertEqual(config.MIN_EPOCHS, 50)
        self.assertEqual(len(config.TOPOLOGY_NETWORKS), 6)
        self.assertNotIn("Limbic", config.TOPOLOGY_NETWORKS)
        self.assertEqual(len(config.WITHIN_NETWORKS), 7)

    def test_binary_threshold_uses_original_network_block(self):
        rng = np.random.default_rng(42)
        matrix = rng.uniform(0.1, 1, (20, 20))
        matrix = (matrix + matrix.T) / 2
        np.fill_diagonal(matrix, 0)
        matrix[:10, :10] *= 0.01
        whole, _ = features.threshold_binary(matrix)
        within, _ = features.threshold_binary(matrix[:10, :10], within_network=True)
        self.assertEqual(whole.sum() / 2, 38)
        self.assertEqual(within.sum() / 2, 9)
        self.assertFalse(np.array_equal(within, whole[:10, :10]))
        self.assertTrue(np.array_equal(within, within.T))
        self.assertTrue(set(np.unique(within)).issubset({0, 1}))

    def test_zero_and_missing_clustering(self):
        disconnected = np.zeros((6, 6))
        for i, j in [(0, 1), (2, 3), (4, 5)]:
            disconnected[i, j] = disconnected[j, i] = 1
        clustering, efficiency = features.graph_metrics(disconnected)
        self.assertTrue(np.isnan(clustering))
        self.assertAlmostEqual(efficiency, 0.2)
        chain = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]])
        self.assertEqual(features.graph_metrics(chain)[0], 0.0)

    def test_freedman_lane_matches_direct_ols(self):
        rng = np.random.default_rng(42)
        n = 60
        group = np.r_[np.zeros(30), np.ones(30)]
        nuisance = np.column_stack([np.ones(n), rng.normal(size=n), rng.integers(0, 2, n)])
        values = rng.normal(size=(n, 8)) + nuisance @ rng.normal(size=(3, 8))
        model = FreedmanLaneT(values, group, nuisance)
        permutations = [np.arange(n)] + [rng.permutation(n) for _ in range(4)]
        direct = np.array([
            [sm.OLS((model.fitted_null + model.residuals[p])[:, e], model.X).fit().tvalues[-1]
             for e in range(values.shape[1])]
            for p in permutations
        ])
        np.testing.assert_allclose(model.t_values(permutations), direct, atol=1e-10)
        np.testing.assert_array_equal(model.t_values(permutations), model.t_values(permutations))

    def test_fdr_is_calculated_not_overridden(self):
        data = pd.DataFrame({"family": ["a"] * 4, "p_value": [0.140247282, 0.008423998, 0.030022118, 0.106115811]})
        result = between.correct_fdr(data, ["family"])
        np.testing.assert_allclose(result.p_corrected, [0.140247282, 0.033695992, 0.060044236, 0.140247282])
        data.loc[1, "p_value"] = np.nan
        self.assertTrue(between.correct_fdr(data, ["family"], require_complete=True).p_corrected.isna().all())

    def test_nbs_reads_standard_pipeline_outputs(self):
        nbs = importlib.import_module("Scripts.16_nbs_statistics")
        rng = np.random.default_rng(42)
        labels = [f"7Networks_LH_{net}_{i}" for net in ("Vis", "SomMot", "DorsAttn") for i in (1, 2)]
        parcels = pd.DataFrame({"ROI Name": labels})
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            spectral = folder / "SPECTRAL"
            spectral.mkdir()
            source_paths = {"ncbp": folder / "conn_ncbp", "ncbphc": folder / "conn_ncbphc"}
            records = []
            for i in range(36):
                group = config.ANALYSIS_GROUPS[i // 12]
                source = "ncbphc" if group == "HC" else "ncbp"
                subject = f"synthetic-{i}"
                records.append({"group": source, "subject": subject, "sample_id": subject,
                                "analysis_group": group, "age": float(rng.uniform(20, 60)), "sex": str(i % 2)})
                destination = source_paths[source] / subject
                destination.mkdir(parents=True)
                matrix = rng.normal(.2, .05, (6, 6))
                matrix = (matrix + matrix.T) / 2
                np.fill_diagonal(matrix, 0)
                pd.DataFrame(matrix, index=labels, columns=labels).to_csv(destination / f"{subject}_aec_matrix_Beta.csv")
            pd.DataFrame(records).to_csv(spectral / "subject_info.csv", index=False)
            settings = {"comparison_dir": folder, "spectral_dir": spectral,
                        "derivpath": source_paths, "load_parcels": lambda: parcels,
                        "NBS_CON_TYPES": ["aec"], "NBS_BANDS": ["Beta"],
                        "NBS_THRESH_LIST": [2.0, 3.0], "NBS_K": 9}
            with patch.dict(os.environ):
                os.environ.pop("NBS_INPUT_RESULTS", None)
                with patch.multiple(nbs, **settings):
                    nbs.main()
            components = pd.read_csv(folder / "nbs_components_all_pairs_thresholds.csv")
            self.assertEqual(len(components[["comparison", "primary_threshold_t"]].drop_duplicates()), 6)
            self.assertTrue(components.statistic.eq("OLS t adjusted for age and sex (Freedman-Lane)").all())
            self.assertTrue(components.n_permutations.eq(9).all())

    def test_between_bootstrap_output_and_reproducibility(self):
        rng = np.random.default_rng(42)
        pairs = [("Vis", "SomMot"), ("Vis", "DorsAttn"), ("SomMot", "DorsAttn")]
        rows = []
        for subject in range(90):
            group = config.ANALYSIS_GROUPS[subject // 30]
            age, sex, intercept = rng.uniform(20, 60), str(subject % 2), rng.normal(0, .1)
            for band in ("Alpha", "Beta"):
                for a, b in pairs:
                    rows.append({"sample_id": f"synthetic_{subject}", "analysis_group": group,
                                 "age": age, "sex": sex, "network_pair": f"{a}__{b}",
                                 "con_type": "aec", "freq_band": band,
                                 "mean_between_connectivity": .01 * age + intercept + rng.normal(0, .1)})
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            pd.DataFrame(rows).to_csv(folder / "subject_metrics.csv", index=False)
            settings = {"INPUT_DIR": folder, "OUTPUT_DIR": folder,
                        "BOOTSTRAP_DIR": folder / "bootstrap_interaction_sensitivity",
                        "network_pairs": pairs, "con_types": ["aec"],
                        "freq_bands": {"Alpha": [8, 12.9], "Beta": [13, 29.9]}, "N_BOOT": 5}
            with patch.multiple(between, **settings):
                between.main()
                first = pd.read_csv(folder / "bootstrap_interaction_sensitivity/bootstrap_draws.csv")
                between.main()
                second = pd.read_csv(folder / "bootstrap_interaction_sensitivity/bootstrap_draws.csv")
            pd.testing.assert_frame_equal(first, second)
            self.assertTrue(first.status.eq("ok").all())
            contrasts = pd.read_csv(folder / "GEE_contrasts.csv")
            means = pd.read_csv(folder / "GEE_adjusted_means.csv")
            self.assertEqual(len(contrasts), 18)
            self.assertTrue(contrasts.interaction_p_bootstrap_corrected.notna().all())
            for row in contrasts.itertuples():
                selected = means.loc[means.band.eq(row.band) & means.network_pair.eq(row.network_pair)].set_index("analysis_group")
                self.assertAlmostEqual(selected.loc[row.first_group, "adjusted_mean"] - selected.loc[row.second_group, "adjusted_mean"], row.beta)


if __name__ == "__main__":
    unittest.main()
