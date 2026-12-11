"""Between-network GEE with wild-cluster bootstrap interaction sensitivity."""

import json
import warnings
from collections import Counter

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from patsy import build_design_matrices
from statsmodels.stats.multitest import multipletests
from statsmodels.tools.sm_exceptions import ConvergenceWarning

from config import (
    ANALYSIS_GROUPS,
    network_pairs,
    comparison_dir,
    comparison_specs,
    con_types,
    freq_bands,
    N_RESAMPLES,
    SEED,
)


N_BOOT = N_RESAMPLES
BOOTSTRAP_SEED = SEED
MAXITER = 100

INTERACTION_TERM = "analysis_group:network_pair"

INPUT_DIR = comparison_dir / "between_network_connectivity"
OUTPUT_DIR = INPUT_DIR
BOOTSTRAP_DIR = INPUT_DIR / "bootstrap_interaction_sensitivity"


def correct_fdr(
    data,
    family_cols,
    p_column="p_value",
    corrected_column="p_corrected",
    require_complete=False,
):
    data = data.copy()
    data[p_column] = pd.to_numeric(data[p_column], errors="coerce")
    data[corrected_column] = np.nan

    for _, family in data.groupby(
        family_cols, sort=False, observed=True
    ):
        valid = family[p_column].notna() & np.isfinite(family[p_column])

        if require_complete and not valid.all():
            continue

        indices = family.index[valid]
        if len(indices):
            data.loc[indices, corrected_column] = multipletests(
                data.loc[indices, p_column],
                method="fdr_bh",
            )[1]

    return data


def fit_formula_gee(formula, data):
    result = smf.gee(
        formula=formula,
        groups="sample_id",
        data=data,
        family=sm.families.Gaussian(),
        cov_struct=sm.cov_struct.Exchangeable(),
    ).fit(
        cov_type="robust",
        maxiter=MAXITER,
    )

    if not result.converged:
        raise RuntimeError("GEE did not converge")

    if not np.isfinite(np.asarray(result.params)).all():
        raise RuntimeError("GEE returned non-finite coefficients")

    return result


def interaction_wald(result, interaction_indices):
    coefficients = np.asarray(result.params)[interaction_indices]
    covariance = np.asarray(result.cov_params())[
        np.ix_(interaction_indices, interaction_indices)
    ]
    covariance = (covariance + covariance.T) / 2

    if not np.isfinite(covariance).all():
        raise RuntimeError("Non-finite interaction covariance")

    eigenvalues = np.linalg.eigvalsh(covariance)

    if (
        eigenvalues[-1] <= 0
        or eigenvalues[0] <= eigenvalues[-1] * 1e-12
    ):
        raise RuntimeError(
            "Interaction covariance is singular or ill-conditioned"
        )

    statistic = float(
        coefficients @ np.linalg.solve(covariance, coefficients)
    )

    if not np.isfinite(statistic) or statistic < -1e-8:
        raise RuntimeError("Invalid interaction Wald statistic")

    condition_number = float(eigenvalues[-1] / eigenvalues[0])
    return max(statistic, 0.0), condition_number


def adjusted_null_residuals(null_result, cluster_codes):
    """Cluster HC2 adjustment in the null model's working-covariance scale."""
    design = np.asarray(null_result.model.exog, dtype=float)
    residuals = np.asarray(null_result.resid_response, dtype=float)

    if np.linalg.matrix_rank(design) != design.shape[1]:
        raise RuntimeError("Null-model design matrix is rank deficient")

    rho = float(np.asarray(null_result.cov_struct.dep_params).squeeze())
    if not np.isfinite(rho):
        raise RuntimeError("Invalid null-model working correlation")

    blocks = []
    information = np.zeros((design.shape[1], design.shape[1]))

    for cluster in np.unique(cluster_codes):
        indices = np.flatnonzero(cluster_codes == cluster)
        size = len(indices)

        correlation = np.full((size, size), rho)
        np.fill_diagonal(correlation, 1.0)

        try:
            chol = np.linalg.cholesky(correlation)
        except np.linalg.LinAlgError as exc:
            raise RuntimeError(
                "Null working-correlation matrix is not positive definite"
            ) from exc

        whitened_design = np.linalg.solve(chol, design[indices])
        whitened_residuals = np.linalg.solve(chol, residuals[indices])

        information += whitened_design.T @ whitened_design

        blocks.append(
            (indices, chol, whitened_design, whitened_residuals)
        )

    adjusted = np.empty_like(residuals)
    minimum_remaining_leverage = np.inf

    for indices, chol, whitened_design, whitened_residuals in blocks:
        leverage = whitened_design @ np.linalg.solve(
            information, whitened_design.T
        )
        remaining = np.eye(len(indices)) - leverage
        remaining = (remaining + remaining.T) / 2

        eigenvalues, eigenvectors = np.linalg.eigh(remaining)
        minimum_remaining_leverage = min(
            minimum_remaining_leverage,
            float(eigenvalues.min()),
        )

        if eigenvalues.min() <= 1e-10:
            raise RuntimeError(
                "Cluster leverage is too high for the HC2 adjustment"
            )

        adjusted_whitened = eigenvectors @ (
            (eigenvectors.T @ whitened_residuals)
            / np.sqrt(eigenvalues)
        )
        adjusted[indices] = chol @ adjusted_whitened

    if not np.isfinite(adjusted).all():
        raise RuntimeError("Non-finite adjusted null residuals")

    return adjusted, rho, minimum_remaining_leverage


def bootstrap_interaction(
    data,
    metric,
    full_result,
    n_boot,
    seed,
):
    if n_boot < 1:
        raise ValueError("n_boot must be positive")

    null_formula = (
        f"{metric} ~ analysis_group + network_pair + age + C(sex)"
    )
    null_result = fit_formula_gee(null_formula, data)

    design_info = full_result.model.data.design_info
    interaction_slice = design_info.term_name_slices[INTERACTION_TERM]
    interaction_indices = np.arange(len(full_result.params))[
        interaction_slice
    ]

    if len(interaction_indices) == 0:
        raise RuntimeError("No interaction coefficients were found")

    full_design = np.asarray(full_result.model.exog, dtype=float)

    if np.linalg.matrix_rank(full_design) != full_design.shape[1]:
        raise RuntimeError("Full-model design matrix is rank deficient")

    observed_wald, observed_condition = interaction_wald(
        full_result, interaction_indices
    )

    cluster_codes, cluster_labels = pd.factorize(
        data["sample_id"], sort=True
    )
    null_mean = np.asarray(null_result.fittedvalues, dtype=float)

    residuals, null_rho, minimum_leverage = adjusted_null_residuals(
        null_result, cluster_codes
    )

    rng = np.random.default_rng(seed)
    draws = []
    failures = Counter()
    exceedances = 0

    for draw in range(n_boot):
        # One weight per participant, shared by all their network pairs.
        weights = rng.choice(
            np.array([-1.0, 1.0]),
            size=len(cluster_labels),
        )
        bootstrap_outcome = (
            null_mean + residuals * weights[cluster_codes]
        )

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                warnings.simplefilter("error", RuntimeWarning)

                fitted = sm.GEE(
                    endog=bootstrap_outcome,
                    exog=full_design,
                    groups=cluster_codes,
                    family=sm.families.Gaussian(),
                    cov_struct=sm.cov_struct.Exchangeable(),
                ).fit(
                    cov_type="robust",
                    maxiter=MAXITER,
                )

                if not fitted.converged:
                    raise RuntimeError("Bootstrap GEE did not converge")

                statistic, condition = interaction_wald(
                    fitted, interaction_indices
                )

            exceedances += int(statistic >= observed_wald)

            draws.append(
                {
                    "draw": draw + 1,
                    "wald_statistic": statistic,
                    "covariance_condition_number": condition,
                    "status": "ok",
                    "error": "",
                }
            )

        except (
            RuntimeError,
            ValueError,
            FloatingPointError,
            np.linalg.LinAlgError,
            Warning,
        ) as exc:
            message = f"{type(exc).__name__}: {exc}"
            failures[message] += 1

            draws.append(
                {
                    "draw": draw + 1,
                    "wald_statistic": np.nan,
                    "covariance_condition_number": np.nan,
                    "status": "failed",
                    "error": message,
                }
            )

    n_failed = sum(failures.values())
    n_success = n_boot - n_failed

    # Do not infer a P value from a selectively retained set of successful fits.
    if n_failed == 0:
        p_bootstrap = (exceedances + 1) / (n_boot + 1)
        monte_carlo_se = np.sqrt(
            p_bootstrap * (1 - p_bootstrap) / n_boot
        )
    else:
        p_bootstrap = np.nan
        monte_carlo_se = np.nan

    summary = {
        "wald_observed": observed_wald,
        "interaction_df": len(interaction_indices),
        "p_bootstrap": p_bootstrap,
        "bootstrap_mc_se": monte_carlo_se,
        "bootstrap_requested": n_boot,
        "bootstrap_successful": n_success,
        "bootstrap_failed": n_failed,
        "bootstrap_exceedances": exceedances,
        "bootstrap_seed": int(seed),
        "bootstrap_status": (
            "complete" if n_failed == 0 else "incomplete"
        ),
        "bootstrap_method": (
            "Null-restricted participant wild bootstrap; "
            "Rademacher weights; working-scale cluster HC2 residuals; "
            "robust studentized Wald statistic"
        ),
        "null_formula": null_formula,
        "null_working_correlation": null_rho,
        "minimum_eigenvalue_I_minus_H": minimum_leverage,
        "observed_covariance_condition_number": observed_condition,
        "failure_details": json.dumps(dict(failures)),
    }

    return summary, pd.DataFrame(draws)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    BOOTSTRAP_DIR.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(INPUT_DIR / "subject_metrics.csv")
    metric = "mean_between_connectivity"
    analysis_type = "between_network_connectivity"
    pair_order = [f"{a}__{b}" for a, b in network_pairs]

    data = data.loc[
        data["analysis_group"].isin(ANALYSIS_GROUPS)
        & data["freq_band"].isin(freq_bands)
        & data["network_pair"].isin(pair_order)
    ].copy()

    data["analysis_group"] = pd.Categorical(
        data["analysis_group"],
        categories=ANALYSIS_GROUPS,
    )
    data["network_pair"] = pd.Categorical(
        data["network_pair"],
        categories=pair_order,
    )
    data["age"] = pd.to_numeric(
        data["age"], errors="coerce"
    ).replace([np.inf, -np.inf], np.nan)

    model_rows = []
    term_tables = []
    contrast_rows = []
    adjusted_rows = []
    bootstrap_rows = []
    bootstrap_draws = []

    seed_streams = np.random.SeedSequence(
        BOOTSTRAP_SEED
    ).spawn(len(con_types) * len(freq_bands))
    seed_index = 0

    for con_type in con_types:
        for band in freq_bands:
            model_seed = int(
                seed_streams[seed_index].generate_state(1)[0]
            )
            seed_index += 1

            df = data.loc[
                data["con_type"].eq(con_type)
                & data["freq_band"].eq(band)
            ].copy()

            df[metric] = pd.to_numeric(
                df[metric], errors="coerce"
            ).replace([np.inf, -np.inf], np.nan)

            df = df.dropna(
                subset=[
                    "sample_id",
                    "analysis_group",
                    "network_pair",
                    "age",
                    "sex",
                    metric,
                ]
            ).copy()

            df = df.sort_values(
                ["sample_id", "network_pair"]
            ).reset_index(drop=True)

            model_label = f"{con_type} | {band}"

            if df.empty:
                raise ValueError(f"No valid observations: {model_label}")

            if df.duplicated(["sample_id", "network_pair"]).any():
                raise ValueError(
                    f"Duplicate participant-pair rows: {model_label}"
                )

            for column in ["analysis_group", "age", "sex"]:
                if df.groupby("sample_id", observed=True)[column].nunique().gt(1).any():
                    raise ValueError(
                        f"Inconsistent participant {column}: {model_label}"
                    )

            cell_counts = df.groupby(
                ["analysis_group", "network_pair"],
                observed=False,
            ).size()

            if cell_counts.eq(0).any():
                raise ValueError(
                    f"An expected group-pair cell is empty: {model_label}"
                )

            formula = (
                f"{metric} ~ analysis_group * network_pair "
                "+ age + C(sex)"
            )
            result = fit_formula_gee(formula, df)

            metadata = {
                "analysis_type": analysis_type,
                "con_type": con_type,
                "metric": metric,
                "band": band,
                "model": "Three-group GEE",
                "n_rows": len(df),
                "n_subjects": df["sample_id"].nunique(),
                "converged": bool(result.converged),
            }

            model_rows.append(
                {
                    **metadata,
                    "formula": formula,
                    "reference_group": "HC",
                    "reference_location": pair_order[0],
                    "covariance_estimator": "robust",
                    **{
                        f"n_{group}": df.loc[
                            df["analysis_group"].eq(group),
                            "sample_id",
                        ].nunique()
                        for group in ANALYSIS_GROUPS
                    },
                }
            )

            terms = (
                result.wald_test_terms(scalar=True)
                .summary_frame()
                .reset_index()
                .rename(
                    columns={
                        "index": "term",
                        "P>chi2": "p_value",
                        "pvalue": "p_value",
                    }
                )
            )

            for column, value in metadata.items():
                terms[column] = value

            term_tables.append(terms)

            print(
                f"{model_label}: running {N_BOOT} "
                "participant-level bootstrap resamples",
                flush=True,
            )

            bootstrap, draws = bootstrap_interaction(
                data=df,
                metric=metric,
                full_result=result,
                n_boot=N_BOOT,
                seed=model_seed,
            )

            bootstrap_rows.append(
                {
                    **metadata,
                    "term": INTERACTION_TERM,
                    **bootstrap,
                }
            )

            for column, value in metadata.items():
                draws[column] = value
            bootstrap_draws.append(draws)

            param_names = list(result.params.index)
            reference = df.drop_duplicates("sample_id")[
                ["age", "sex"]
            ].copy()

            for location in pair_order:
                for group in ANALYSIS_GROUPS:
                    prediction = reference.assign(
                        analysis_group=group,
                        network_pair=location,
                    )

                    design = build_design_matrices(
                        [result.model.data.design_info],
                        prediction,
                    )[0]

                    estimate = result.t_test(
                        np.asarray(design).mean(axis=0)
                    )
                    ci = np.asarray(
                        estimate.conf_int()
                    ).ravel()

                    observed = df.loc[
                        df["analysis_group"].eq(group)
                        & df["network_pair"].eq(location),
                        metric,
                    ]

                    adjusted_rows.append(
                        {
                            **metadata,
                            "network_pair": location,
                            "analysis_group": group,
                            "n": len(observed),
                            "observed_mean": observed.mean(),
                            "observed_sd": observed.std(),
                            "adjusted_mean": float(
                                np.squeeze(estimate.effect)
                            ),
                            "se": float(np.squeeze(estimate.sd)),
                            "ci_low": ci[0],
                            "ci_high": ci[1],
                            "inference_method": "Wald robust GEE",
                        }
                    )

            def group_vector(group, network_pair):
                vector = np.zeros(len(param_names))

                if group != "HC":
                    main_term = f"analysis_group[T.{group}]"
                    vector[param_names.index(main_term)] = 1.0

                    if network_pair != pair_order[0]:
                        interaction = (
                            f"{main_term}:network_pair[T.{network_pair}]"
                        )
                        vector[param_names.index(interaction)] = 1.0

                return vector

            for network_pair in pair_order:
                pair_df = df.loc[
                    df["network_pair"].eq(network_pair)
                ]

                for spec in comparison_specs:
                    first = spec["first_group"]
                    second = spec["second_group"]

                    contrast_vector = (
                        group_vector(first, network_pair)
                        - group_vector(second, network_pair)
                    )
                    test = result.t_test(contrast_vector)
                    ci = np.asarray(test.conf_int()).ravel()

                    first_values = pair_df.loc[
                        pair_df["analysis_group"].eq(first),
                        metric,
                    ]
                    second_values = pair_df.loc[
                        pair_df["analysis_group"].eq(second),
                        metric,
                    ]

                    contrast_rows.append(
                        {
                            **metadata,
                            "comparison": spec["comparison_display"],
                            "first_group": first,
                            "second_group": second,
                            "network_pair": network_pair,
                            "contrast": "First_minus_second",
                            "n_first": len(first_values),
                            "mean_first": first_values.mean(),
                            "sd_first": first_values.std(ddof=1),
                            "n_second": len(second_values),
                            "mean_second": second_values.mean(),
                            "sd_second": second_values.std(ddof=1),
                            "beta": float(np.squeeze(test.effect)),
                            "se": float(np.squeeze(test.sd)),
                            "z": float(np.squeeze(test.tvalue)),
                            "p_value": float(np.squeeze(test.pvalue)),
                            "ci_low": ci[0],
                            "ci_high": ci[1],
                            "contrast_inference_method": "Wald robust GEE",
                        }
                    )

    models = pd.DataFrame(model_rows)
    terms = pd.concat(term_tables, ignore_index=True)
    contrasts = pd.DataFrame(contrast_rows)
    bootstrap = pd.DataFrame(bootstrap_rows)

    omnibus_family = [
        "analysis_type",
        "con_type",
        "term",
        "metric",
    ]
    contrast_family = [
        "comparison",
        "analysis_type",
        "con_type",
        "metric",
        "band",
    ]
    model_keys = [
        "analysis_type",
        "con_type",
        "metric",
        "band",
    ]

    terms = correct_fdr(terms, omnibus_family)
    terms["significant_corrected"] = np.where(
        terms["p_corrected"].lt(0.05), "Yes", "No"
    )

    contrasts = correct_fdr(contrasts, contrast_family)
    contrasts["significant_corrected"] = np.where(
        contrasts["p_corrected"].lt(0.05), "Yes", "No"
    )

    # A failed bootstrap model leaves its entire FDR family unresolved.
    bootstrap = correct_fdr(
        bootstrap,
        omnibus_family,
        p_column="p_bootstrap",
        corrected_column="p_bootstrap_corrected",
        require_complete=True,
    )

    bootstrap["significant_bootstrap_corrected"] = pd.Series(
        pd.NA,
        index=bootstrap.index,
        dtype="string",
    )
    complete = bootstrap["p_bootstrap_corrected"].notna()
    bootstrap.loc[
        complete, "significant_bootstrap_corrected"
    ] = np.where(
        bootstrap.loc[complete, "p_bootstrap_corrected"].lt(0.05),
        "Yes",
        "No",
    )

    interaction_results = terms.loc[
        terms["term"].eq(INTERACTION_TERM),
        model_keys + ["p_value", "p_corrected"],
    ].rename(
        columns={
            "p_value": "interaction_p_wald",
            "p_corrected": "interaction_p_corrected",
        }
    )

    bootstrap_fields = bootstrap[
        model_keys
        + [
            "p_bootstrap",
            "p_bootstrap_corrected",
            "bootstrap_status",
            "bootstrap_failed",
        ]
    ].rename(
        columns={
            "p_bootstrap": "interaction_p_bootstrap",
            "p_bootstrap_corrected": (
                "interaction_p_bootstrap_corrected"
            ),
        }
    )

    contrasts = contrasts.merge(
        interaction_results,
        on=model_keys,
        how="left",
        validate="many_to_one",
    ).merge(
        bootstrap_fields,
        on=model_keys,
        how="left",
        validate="many_to_one",
    )

    interaction_comparison = interaction_results.merge(
        bootstrap,
        on=model_keys,
        how="left",
        validate="one_to_one",
    )

    models.to_csv(
        OUTPUT_DIR / "model_info.csv",
        index=False,
    )
    terms.to_csv(
        OUTPUT_DIR / "GEE_omnibus.csv",
        index=False,
    )
    contrasts.to_csv(
        OUTPUT_DIR / "GEE_contrasts.csv",
        index=False,
    )
    pd.DataFrame(adjusted_rows).to_csv(
        OUTPUT_DIR / "GEE_adjusted_means.csv",
        index=False,
    )
    interaction_comparison.to_csv(
        BOOTSTRAP_DIR / "GEE_interaction_bootstrap_comparison.csv",
        index=False,
    )
    pd.concat(bootstrap_draws, ignore_index=True).to_csv(
        BOOTSTRAP_DIR / "bootstrap_draws.csv",
        index=False,
    )

    if bootstrap["bootstrap_failed"].gt(0).any():
        warnings.warn(
            "Some bootstrap fits failed. Affected bootstrap P values "
            "and FDR families are unresolved. Check the comparison "
            "table and bootstrap_draws.csv.",
            RuntimeWarning,
        )

    print(f"Saved GEE results to: {OUTPUT_DIR}; bootstrap diagnostics to: {BOOTSTRAP_DIR}", flush=True)


if __name__ == "__main__":
    main()
