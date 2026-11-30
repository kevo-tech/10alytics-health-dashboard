from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.stats import t as student_t


PHASES = ("Pre-Pandemic", "Acute Pandemic", "Recovery", "Post-Pandemic")
BASELINE_PHASE = "Pre-Pandemic"
BASELINE_START = "2018-01-01"
BASELINE_END = "2020-03-31"

ANALYSIS_METRICS = (
    "icu_occupancy_pct",
    "ed_4hr_pct",
    "elective_wait_weeks",
    "excess_mortality_per_100k",
    "mortality_per_1000",
    "health_spend_per_capita_usd",
    "beds_per_1000",
    "avg_length_of_stay_days",
    "doctors_per_1000",
    "nurses_per_1000",
    "vacancy_rate_pct",
    "burnout_index",
    "international_recruit_pct",
)

RECOVERY_INDICATORS = {
    "icu": {
        "measure": "icu_occupancy_pct",
        "label": "ICU occupancy",
        "unit": "%",
        "tolerance": "Post mean <= own baseline + 2 percentage points",
    },
    "ed": {
        "measure": "ed_4hr_pct",
        "label": "ED within 4 hours",
        "unit": "%",
        "tolerance": "Post mean >= own baseline - 3 percentage points",
    },
    "wait": {
        "measure": "elective_wait_weeks",
        "label": "Elective wait",
        "unit": "weeks",
        "tolerance": "Post mean <= 110% of own baseline",
    },
    "excess": {
        "measure": "excess_mortality_per_100k",
        "label": "Excess mortality",
        "unit": "per 100k",
        "tolerance": "Post mean <= 5 per 100k",
    },
}

DEA_INPUTS = (
    "health_spend_per_capita_usd",
    "beds_per_1000",
    "staff_per_1000",
)

DEA_INPUT_LABELS = (
    "health_spend_per_capita_usd",
    "beds_per_1000",
    "doctors_per_1000 + nurses_per_1000",
)

DEA_OUTPUTS = (
    "ed_4hr_pct",
    "inverse_elective_wait",
    "survival_proxy",
)

WORKFORCE_METRICS = (
    "doctors_per_1000",
    "nurses_per_1000",
    "vacancy_rate_pct",
    "burnout_index",
    "international_recruit_pct",
)

COUNTRY_META = (
    "country_name",
    "iso3",
    "who_region",
    "income_group",
    "healthcare_model",
    "population_millions",
)

INCOME_COLORS = {
    "High income": "#0072B2",
    "Upper middle income": "#E69F00",
    "Lower middle income": "#009E73",
    "Low income": "#CC79A7",
}


def _require_columns(frame: pd.DataFrame, columns: Sequence[str], label: str) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{label} is missing required columns: {', '.join(missing)}")


def build_country_panel(merged: pd.DataFrame) -> pd.DataFrame:
    """Aggregate system-quarter observations to population-weighted country-quarter rows."""
    required = (
        "system_id",
        "country_id",
        "population_thousands",
        "quarter_start_date",
        "quarter_end_date",
        "year",
        "quarter",
        "year_quarter",
        "pandemic_phase",
        *COUNTRY_META,
        *ANALYSIS_METRICS,
    )
    _require_columns(merged, required, "Merged dataset")
    if merged.duplicated(["system_id", "year_quarter"]).any():
        raise ValueError("Merged dataset contains duplicate system-quarter observations.")
    if merged["population_thousands"].isna().any() or (merged["population_thousands"] <= 0).any():
        raise ValueError("Every system must have a positive, non-null population weight.")

    source = merged.copy()
    source["quarter_start_date"] = pd.to_datetime(source["quarter_start_date"], errors="raise")
    source["quarter_end_date"] = pd.to_datetime(source["quarter_end_date"], errors="raise")

    group_columns = ["country_id", "year_quarter"]
    grouped = source.groupby(group_columns, sort=True, observed=True)
    panel = grouped.size().rename("system_count").to_frame()
    panel["year"] = grouped["year"].first()
    panel["quarter"] = grouped["quarter"].first()
    panel["quarter_start_date"] = grouped["quarter_start_date"].first()
    panel["quarter_end_date"] = grouped["quarter_end_date"].first()
    panel["pandemic_phase"] = grouped["pandemic_phase"].first()
    for column in COUNTRY_META:
        panel[column] = grouped[column].first()

    for column in ANALYSIS_METRICS:
        numerator = source[column].fillna(0) * source["population_thousands"]
        denominator = source["population_thousands"].where(source[column].notna(), 0)
        numerator_sum = numerator.groupby(
            [source["country_id"], source["year_quarter"]], sort=True
        ).sum()
        denominator_sum = denominator.groupby(
            [source["country_id"], source["year_quarter"]], sort=True
        ).sum()
        panel[column] = numerator_sum / denominator_sum.replace(0, np.nan)

    panel = panel.reset_index().sort_values(["country_id", "quarter_start_date"]).reset_index(drop=True)
    panel["staff_per_1000"] = panel["doctors_per_1000"] + panel["nurses_per_1000"]
    panel["quarter_index"] = panel["year"].astype(int) * 4 + panel["quarter"].astype(int)

    baseline_dates = panel["quarter_start_date"].between(
        pd.Timestamp(BASELINE_START), pd.Timestamp(BASELINE_END), inclusive="both"
    )
    baseline = panel.loc[baseline_dates].groupby("country_id", sort=True)
    baseline_counts = baseline["year_quarter"].nunique()
    if baseline_counts.empty or not baseline_counts.eq(9).all():
        raise ValueError("Each country must have all 9 quarters in the 2018 Q1-2020 Q1 baseline.")
    baseline_columns = [item["measure"] for item in RECOVERY_INDICATORS.values()]
    baseline_means = (
        baseline[baseline_columns]
        .mean()
        .add_prefix("baseline_")
        .reset_index()
    )
    panel = panel.merge(baseline_means, on="country_id", how="left", validate="many_to_one")

    country_info = (
        source[["country_id", "system_id", "population_thousands"]]
        .drop_duplicates("system_id")
        .groupby("country_id", sort=True, as_index=False)
        .agg(
            system_count_country=("system_id", "nunique"),
            population_thousands_total=("population_thousands", "sum"),
        )
    )
    panel = panel.merge(country_info, on="country_id", how="left", validate="many_to_one")
    panel["wait_strain_pct"] = (
        panel["elective_wait_weeks"] / panel["baseline_elective_wait_weeks"] - 1
    ) * 100
    return panel


def add_capacity_strain_index(panel: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    """Add equal-weight CSI and a first-principal-component sensitivity score."""
    result = panel.copy()
    components = pd.DataFrame(index=result.index)
    components["icu_strain"] = (
        result["icu_occupancy_pct"] - result["baseline_icu_occupancy_pct"]
    )
    components["wait_strain"] = (
        result["elective_wait_weeks"] / result["baseline_elective_wait_weeks"] - 1
    ) * 100
    components["ed_degradation"] = (
        result["baseline_ed_4hr_pct"] - result["ed_4hr_pct"]
    )
    components["staff_vacancy"] = result["vacancy_rate_pct"]
    if components.isna().any().any():
        raise ValueError("CSI inputs contain missing values after country weighting.")

    scaled = pd.DataFrame(index=components.index)
    for column in components:
        minimum = float(components[column].min())
        maximum = float(components[column].max())
        scaled[column] = (
            (components[column] - minimum) / (maximum - minimum)
            if maximum > minimum
            else 0.0
        )
    result["CSI"] = scaled.mean(axis=1) * 100

    standardized = (scaled - scaled.mean()) / scaled.std(ddof=0).replace(0, 1)
    eigenvalues, eigenvectors = np.linalg.eigh(np.cov(standardized.to_numpy(), rowvar=False))
    loadings = np.abs(eigenvectors[:, int(np.argmax(eigenvalues))])
    weights = loadings / loadings.sum()
    pca_weights = dict(zip(scaled.columns, weights.tolist()))
    result["CSI_PCA"] = scaled.to_numpy().dot(weights) * 100
    for column in components:
        result[f"csi_component_{column}"] = components[column]
        result[f"csi_scaled_{column}"] = scaled[column]
    return result, pca_weights


def build_phase_summary(panel: pd.DataFrame) -> pd.DataFrame:
    value_columns = list(ANALYSIS_METRICS) + ["staff_per_1000", "CSI", "CSI_PCA"]
    grouped = panel.groupby(["country_id", "pandemic_phase"], sort=True, observed=True)
    summary = grouped[value_columns].mean().reset_index()
    metadata = panel.groupby("country_id", sort=True)[list(COUNTRY_META)].first().reset_index()
    return summary.merge(metadata, on="country_id", how="left", validate="many_to_one")


def _recovery_condition(indicator: str, post_value: float, baseline: float) -> bool:
    if indicator == "icu":
        return post_value <= baseline + 2
    if indicator == "ed":
        return post_value >= baseline - 3
    if indicator == "wait":
        return post_value <= baseline * 1.10
    return post_value <= 5


def _quarters_to_return(
    country_rows: pd.DataFrame, indicator: str, baseline: float
) -> float:
    measure = RECOVERY_INDICATORS[indicator]["measure"]
    acute = country_rows.loc[country_rows["pandemic_phase"].eq("Acute Pandemic")]
    if acute.empty:
        return np.nan
    if indicator == "ed":
        peak_row = acute.loc[acute[measure].idxmin()]
    else:
        peak_row = acute.loc[acute[measure].idxmax()]
    after_peak = country_rows.loc[
        country_rows["quarter_start_date"] > peak_row["quarter_start_date"]
    ].sort_values("quarter_start_date")
    for _, row in after_peak.iterrows():
        if _recovery_condition(indicator, float(row[measure]), baseline):
            return float(row["quarter_index"] - peak_row["quarter_index"])
    return np.nan


def build_recovery_table(
    panel: pd.DataFrame, phase_summary: pd.DataFrame
) -> pd.DataFrame:
    phases = {
        phase: phase_summary.loc[phase_summary["pandemic_phase"].eq(phase)]
        .set_index("country_id")
        for phase in ("Pre-Pandemic", "Acute Pandemic", "Post-Pandemic")
    }
    countries = phases["Pre-Pandemic"].index
    recovery = phases["Pre-Pandemic"][list(COUNTRY_META)].copy()
    for indicator, details in RECOVERY_INDICATORS.items():
        measure = details["measure"]
        recovery[f"{indicator}_baseline"] = phases["Pre-Pandemic"].loc[countries, measure]
        recovery[f"{indicator}_acute"] = phases["Acute Pandemic"].loc[countries, measure]
        recovery[f"{indicator}_post"] = phases["Post-Pandemic"].loc[countries, measure]
        recovery[f"{indicator}_back"] = [
            _recovery_condition(indicator, float(post), float(base))
            for post, base in zip(
                recovery[f"{indicator}_post"], recovery[f"{indicator}_baseline"]
            )
        ]

    return_quarters: dict[str, list[float]] = {indicator: [] for indicator in RECOVERY_INDICATORS}
    for country_id in countries:
        rows = panel.loc[panel["country_id"].eq(country_id)]
        for indicator in RECOVERY_INDICATORS:
            baseline = float(recovery.loc[country_id, f"{indicator}_baseline"])
            return_quarters[indicator].append(
                _quarters_to_return(rows, indicator, baseline)
            )
    for indicator, values in return_quarters.items():
        recovery[f"{indicator}_quarters_to_return"] = values

    back_columns = [f"{indicator}_back" for indicator in RECOVERY_INDICATORS]
    recovery["indicators_back"] = recovery[back_columns].sum(axis=1).astype(int)
    recovery["recovery_status"] = np.select(
        [recovery["indicators_back"].eq(4), recovery["indicators_back"].ge(1)],
        ["Recovered", "Partially recovered"],
        default="Not recovered",
    )
    return recovery.reset_index()


def build_scorecard(
    panel: pd.DataFrame,
    phase_summary: pd.DataFrame,
    recovery: pd.DataFrame,
    post_dea: pd.DataFrame,
    selected_phase: str = "Post-Pandemic",
) -> pd.DataFrame:
    if selected_phase not in PHASES:
        raise ValueError(f"Unknown pandemic phase: {selected_phase}")
    country_info = phase_summary.groupby("country_id", sort=True)[
        list(COUNTRY_META)
    ].first()
    phase_metrics = phase_summary.loc[
        phase_summary["pandemic_phase"].isin([selected_phase, "Post-Pandemic", "Acute Pandemic"])
    ]
    selected = phase_metrics.loc[
        phase_metrics["pandemic_phase"].eq(selected_phase)
    ].set_index("country_id")
    post = phase_metrics.loc[
        phase_metrics["pandemic_phase"].eq("Post-Pandemic")
    ].set_index("country_id")
    acute = panel.loc[panel["pandemic_phase"].eq("Acute Pandemic")]
    peak_indices = acute.groupby("country_id")["CSI"].idxmax()
    peak = acute.loc[peak_indices].set_index("country_id")

    scorecard = country_info.copy()
    scorecard["current_strain_csi"] = post["CSI"]
    scorecard["peak_strain_csi"] = peak["CSI"]
    scorecard["peak_strain_quarter"] = peak["year_quarter"]
    scorecard["selected_phase_csi"] = selected["CSI"]
    scorecard["dea_efficiency"] = post_dea.set_index("country_id")["dea_score"]
    scorecard = scorecard.join(
        recovery.set_index("country_id")[["recovery_status", "indicators_back"]],
        how="left",
    )
    scorecard = scorecard.reset_index()
    scorecard["current_strain_rank"] = scorecard["current_strain_csi"].rank(
        ascending=False, method="min"
    ).astype(int)
    scorecard["peak_strain_rank"] = scorecard["peak_strain_csi"].rank(
        ascending=False, method="min"
    ).astype(int)
    scorecard["recovery_rank"] = scorecard["indicators_back"].rank(
        ascending=False, method="min"
    ).astype(int)
    scorecard["dea_rank"] = scorecard["dea_efficiency"].rank(
        ascending=False, method="min"
    ).astype(int)
    scorecard["selected_phase_rank"] = scorecard["selected_phase_csi"].rank(
        ascending=False, method="min"
    ).astype(int)
    strain_median = float(scorecard["current_strain_csi"].median())
    efficiency_median = float(scorecard["dea_efficiency"].median())
    high_strain = scorecard["current_strain_csi"] >= strain_median
    low_efficiency = scorecard["dea_efficiency"] < efficiency_median
    scorecard["segment"] = np.select(
        [high_strain & low_efficiency, high_strain & ~low_efficiency,
         ~high_strain & low_efficiency],
        [
            "High strain / low efficiency",
            "High strain / high efficiency",
            "Low strain / low efficiency",
        ],
        default="Low strain / high efficiency",
    )
    return scorecard.sort_values("country_name").reset_index(drop=True)


def build_annual_workforce(
    workforce: pd.DataFrame, merged: pd.DataFrame, panel: pd.DataFrame
) -> pd.DataFrame:
    _require_columns(
        workforce,
        ["system_id", "country_id", "survey_year", *WORKFORCE_METRICS],
        "Annual workforce survey",
    )
    weights = merged[
        ["system_id", "population_thousands"]
    ].drop_duplicates("system_id")
    system_countries = (
        merged[["system_id", "country_id"]]
        .drop_duplicates("system_id")
        .set_index("system_id")["country_id"]
    )
    if not workforce["country_id"].eq(workforce["system_id"].map(system_countries)).all():
        raise ValueError("Annual workforce country IDs do not match their system IDs.")
    source = workforce.merge(
        weights,
        on="system_id",
        how="left",
        validate="many_to_one",
    )
    if source["population_thousands"].isna().any():
        raise ValueError("Annual workforce rows could not be matched to system population weights.")
    if source.duplicated(["system_id", "survey_year"]).any():
        raise ValueError("Annual workforce contains duplicate system-year observations.")
    source["survey_year"] = source["survey_year"].astype(int)
    grouped = source.groupby(["country_id", "survey_year"], sort=True, observed=True)
    result = pd.DataFrame(index=grouped.size().index)
    result["system_count"] = grouped["system_id"].nunique()
    for metric in WORKFORCE_METRICS:
        numerator = (source[metric] * source["population_thousands"]).groupby(
            [source["country_id"], source["survey_year"]], sort=True
        ).sum()
        denominator = source["population_thousands"].where(source[metric].notna(), 0).groupby(
            [source["country_id"], source["survey_year"]], sort=True
        ).sum()
        result[metric] = numerator / denominator.replace(0, np.nan)
    result = result.reset_index().rename(columns={"survey_year": "year"})
    metadata = panel.groupby("country_id", sort=True)[
        list(COUNTRY_META)
    ].first().reset_index()
    return result.merge(metadata, on="country_id", how="left", validate="many_to_one")


def _dea_arrays(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    inputs = frame[list(DEA_INPUTS)].astype(float).to_numpy()
    outputs = np.column_stack(
        [
            frame["ed_4hr_pct"].astype(float).to_numpy(),
            1.0 / frame["elective_wait_weeks"].astype(float).to_numpy(),
            1000.0 - frame["mortality_per_1000"].astype(float).to_numpy(),
        ]
    )
    if (
        not np.isfinite(inputs).all()
        or not np.isfinite(outputs).all()
        or (inputs <= 0).any()
        or (outputs <= 0).any()
    ):
        raise ValueError("DEA inputs and outputs must be finite and strictly positive.")
    return inputs, outputs


def _solve_dea(
    reference_inputs: np.ndarray,
    reference_outputs: np.ndarray,
    target_inputs: np.ndarray,
    target_outputs: np.ndarray,
    returns_to_scale: str,
) -> tuple[float, np.ndarray]:
    input_scale = np.median(reference_inputs, axis=0)
    output_scale = np.median(reference_outputs, axis=0)
    scaled_inputs = reference_inputs / input_scale
    scaled_outputs = reference_outputs / output_scale
    scaled_target_inputs = target_inputs / input_scale
    scaled_target_outputs = target_outputs / output_scale
    dmu_count = len(reference_inputs)
    input_constraints = np.column_stack(
        [scaled_inputs.T, -scaled_target_inputs]
    )
    output_constraints = np.column_stack(
        [-scaled_outputs.T, np.zeros(len(output_scale))]
    )
    constraints = np.vstack([input_constraints, output_constraints])
    bounds = [(0, None)] * dmu_count + [(0, None)]
    equality = None
    equality_rhs = None
    if returns_to_scale == "VRS":
        equality = np.array([[*([1.0] * dmu_count), 0.0]])
        equality_rhs = np.array([1.0])
    result = linprog(
        c=np.array([*([0.0] * dmu_count), 1.0]),
        A_ub=constraints,
        b_ub=np.array(
            [*([0.0] * len(input_scale)), *(-scaled_target_outputs)]
        ),
        A_eq=equality,
        b_eq=equality_rhs,
        bounds=bounds,
        method="highs",
    )
    if not result.success or result.x is None:
        raise RuntimeError(f"DEA optimization failed: {result.message}")
    return float(result.x[-1]), result.x[:dmu_count]


def run_dea(
    phase_frame: pd.DataFrame,
    returns_to_scale: str = "VRS",
    frontier_mode: str = "Pooled",
    super_efficiency: bool = False,
) -> pd.DataFrame:
    if returns_to_scale not in {"VRS", "CRS"}:
        raise ValueError("returns_to_scale must be VRS or CRS.")
    if frontier_mode not in {"Pooled", "Within income group"}:
        raise ValueError("frontier_mode must be Pooled or Within income group.")
    _require_columns(
        phase_frame,
        ["country_id", "country_name", "income_group", *DEA_INPUTS,
         "ed_4hr_pct", "elective_wait_weeks", "mortality_per_1000"],
        "DEA phase data",
    )
    results: list[dict[str, Any]] = []
    if frontier_mode == "Pooled":
        groups = [(None, phase_frame.sort_values("country_id"))]
    else:
        groups = list(
            phase_frame.groupby("income_group", sort=True, observed=True)
        )

    for income_group, group in groups:
        group = group.sort_values("country_id").reset_index(drop=True)
        inputs, outputs = _dea_arrays(group)
        for target_index, target in group.iterrows():
            reference_mask = np.ones(len(group), dtype=bool)
            if super_efficiency:
                reference_mask[target_index] = False
                if not reference_mask.any():
                    score = np.nan
                    lambdas = np.array([])
                    feasible = False
                else:
                    try:
                        score, lambdas = _solve_dea(
                            inputs[reference_mask],
                            outputs[reference_mask],
                            inputs[target_index],
                            outputs[target_index],
                            returns_to_scale,
                        )
                        feasible = True
                    except RuntimeError:
                        score = np.nan
                        lambdas = np.array([])
                        feasible = False
            else:
                score, lambdas = _solve_dea(
                    inputs, outputs, inputs[target_index], outputs[target_index],
                    returns_to_scale,
                )
                feasible = True

            if super_efficiency:
                peer_group = group.loc[reference_mask].reset_index(drop=True)
                peer_inputs = inputs[reference_mask]
            else:
                peer_group = group
                peer_inputs = inputs
            peer_names = []
            peer_spend = np.nan
            if feasible:
                peer_pairs = [
                    (int(index), float(weight))
                    for index, weight in enumerate(lambdas)
                    if weight > 1e-6
                ]
                peer_names = [
                    f"{peer_group.iloc[index]['country_name']} ({weight:.2f})"
                    for index, weight in peer_pairs
                    if int(peer_group.iloc[index]["country_id"]) != int(target["country_id"])
                ]
                if peer_pairs:
                    peer_spend = float(
                        sum(
                            weight * peer_inputs[index, 0]
                            for index, weight in peer_pairs
                        )
                    )

            target_spend = float(target["health_spend_per_capita_usd"])
            spend_gap = (
                max(0.0, (target_spend - peer_spend) / target_spend * 100.0)
                if np.isfinite(peer_spend)
                else np.nan
            )
            result = {
                "country_id": int(target["country_id"]),
                "country_name": target["country_name"],
                "income_group": target["income_group"],
                "dea_score": score,
                "frontier": bool(np.isfinite(score) and score >= 1 - 1e-6),
                "peers": ", ".join(peer_names) if peer_names else (
                    "Frontier" if feasible and not super_efficiency else "No feasible peer set"
                ),
                "peer_mix_spend_usd": peer_spend,
                "spend_gap_pct": spend_gap,
                "dea_feasible": feasible,
                "returns_to_scale": returns_to_scale,
                "frontier_mode": frontier_mode,
            }
            if income_group is not None:
                result["frontier_income_group"] = income_group
            results.append(result)
    return pd.DataFrame(results).sort_values("country_id").reset_index(drop=True)


def build_dea_suite(
    phase_frame: pd.DataFrame, frontier_mode: str = "Pooled"
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    vrs = run_dea(phase_frame, "VRS", frontier_mode)
    crs = run_dea(phase_frame, "CRS", frontier_mode)
    super_vrs = run_dea(phase_frame, "VRS", frontier_mode, super_efficiency=True)
    super_vrs = super_vrs.rename(
        columns={
            "dea_score": "super_efficiency",
            "frontier": "super_eff_frontier",
            "peers": "super_eff_peers",
            "spend_gap_pct": "super_eff_spend_gap_pct",
            "dea_feasible": "super_eff_feasible",
        }
    )
    return vrs, crs, super_vrs


def compute_dea_trend(
    panel: pd.DataFrame, frontier_mode: str = "Pooled"
) -> pd.DataFrame:
    records: list[pd.DataFrame] = []
    for year_quarter, quarter_rows in panel.groupby("year_quarter", sort=True):
        quarter_dea = run_dea(quarter_rows, "VRS", frontier_mode)
        quarter_dea["year_quarter"] = year_quarter
        quarter_dea["quarter_start_date"] = quarter_rows["quarter_start_date"].iloc[0]
        quarter_dea["pandemic_phase"] = quarter_rows["pandemic_phase"].iloc[0]
        records.append(quarter_dea)
    return pd.concat(records, ignore_index=True)


def fit_standardized_ols(
    frame: pd.DataFrame,
    outcome: str,
    predictors: Sequence[str],
    fixed_effects: Sequence[str] = (),
    cluster_column: str | None = None,
    robust_hc3: bool = False,
    log_predictors: Sequence[str] = (),
) -> dict[str, Any]:
    required = list(
        dict.fromkeys(
            [outcome, *predictors, *fixed_effects]
            + ([cluster_column] if cluster_column else [])
        )
    )
    _require_columns(frame, required, "Regression data")
    clean = frame[required].dropna().copy()
    if clean.empty:
        raise ValueError("Regression has no complete observations.")

    y = clean[outcome].astype(float).to_numpy()
    y_sd = float(np.std(y, ddof=0))
    if y_sd <= 0:
        raise ValueError(f"Regression outcome {outcome} has no variation.")
    y = (y - float(np.mean(y))) / y_sd
    design_columns = [np.ones(len(clean))]
    coefficient_names = ["Intercept"]
    predictor_names: list[str] = []
    predictor_scales: dict[str, tuple[float, float]] = {}
    for predictor in predictors:
        values = clean[predictor].astype(float).to_numpy()
        if predictor in log_predictors:
            if (values <= 0).any():
                raise ValueError(f"Log-transformed predictor {predictor} must be positive.")
            values = np.log(values)
        mean = float(np.mean(values))
        sd = float(np.std(values, ddof=0))
        if sd <= 1e-12:
            raise ValueError(f"Regression predictor {predictor} has no variation.")
        predictor_scales[predictor] = (mean, sd)
        design_columns.append((values - mean) / sd)
        coefficient_names.append(predictor)
        predictor_names.append(predictor)

    for fixed_effect in fixed_effects:
        dummies = pd.get_dummies(
            clean[fixed_effect].astype(str),
            prefix=fixed_effect,
            drop_first=True,
            dtype=float,
        )
        for dummy_name in dummies.columns:
            design_columns.append(dummies[dummy_name].to_numpy())
            coefficient_names.append(dummy_name)
    design = np.column_stack(design_columns)
    coefficients, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
    residuals = y - design.dot(coefficients)
    observation_count, parameter_count = design.shape
    bread = np.linalg.pinv(design.T.dot(design))

    if cluster_column:
        clusters = clean[cluster_column].to_numpy()
        unique_clusters = pd.unique(clusters)
        meat = np.zeros((parameter_count, parameter_count))
        for cluster in unique_clusters:
            mask = clusters == cluster
            score = design[mask].T.dot(residuals[mask])
            meat += np.outer(score, score)
        cluster_count = len(unique_clusters)
        correction = (
            cluster_count / (cluster_count - 1)
            * (observation_count - 1) / max(observation_count - parameter_count, 1)
            if cluster_count > 1
            else 1.0
        )
        covariance = bread.dot(meat).dot(bread) * correction
        degrees_freedom = max(cluster_count - 1, 1)
        covariance_method = f"country-clustered ({cluster_count} clusters)"
    else:
        leverage = np.einsum("ij,jk,ik->i", design, bread, design)
        adjusted = residuals / np.maximum(1 - leverage, 1e-8)
        meat = design.T.dot(design * np.square(adjusted)[:, None])
        covariance = bread.dot(meat).dot(bread)
        degrees_freedom = max(observation_count - parameter_count, 1)
        covariance_method = "HC3 robust"
    if not robust_hc3 and not cluster_column:
        covariance_method = "HC3 robust"

    standard_errors = np.sqrt(np.maximum(np.diag(covariance), 0))
    critical = float(student_t.ppf(0.975, degrees_freedom))
    total_sum_squares = float(np.sum(np.square(y - np.mean(y))))
    r_squared = (
        1 - float(np.sum(np.square(residuals))) / total_sum_squares
        if total_sum_squares > 0
        else np.nan
    )
    terms = []
    for name in predictor_names:
        index = coefficient_names.index(name)
        beta = float(coefficients[index])
        standard_error = float(standard_errors[index])
        terms.append(
            {
                "predictor": name,
                "beta": beta,
                "ci_low": beta - critical * standard_error,
                "ci_high": beta + critical * standard_error,
                "std_error": standard_error,
            }
        )
    return {
        "terms": pd.DataFrame(terms),
        "n": int(observation_count),
        "r_squared": r_squared,
        "rank": int(rank),
        "parameters": int(parameter_count),
        "covariance_method": covariance_method,
        "outcome": outcome,
        "predictors": list(predictors),
        "fixed_effects": list(fixed_effects),
        "log_predictors": list(log_predictors),
        "predictor_scales": predictor_scales,
    }


def add_spend_lag(panel: pd.DataFrame, lag_quarters: int) -> pd.DataFrame:
    if lag_quarters not in range(5):
        raise ValueError("Spend lag must be between 0 and 4 quarters.")
    result = panel.sort_values(["country_id", "quarter_start_date"]).copy()
    column = f"spend_lag_{lag_quarters}q"
    if lag_quarters == 0:
        result[column] = result["health_spend_per_capita_usd"]
    else:
        result[column] = result.groupby("country_id", sort=False)[
            "health_spend_per_capita_usd"
        ].shift(lag_quarters)
    return result


def build_driver_models(
    panel: pd.DataFrame,
    phase_summary: pd.DataFrame,
    spend_lag_quarters: int = 0,
) -> dict[str, dict[str, Any]]:
    lagged_panel = add_spend_lag(panel, spend_lag_quarters)
    spend_column = f"spend_lag_{spend_lag_quarters}q"
    post = phase_summary.loc[
        phase_summary["pandemic_phase"].eq("Post-Pandemic")
    ].copy()
    model_a = fit_standardized_ols(
        panel,
        "excess_mortality_per_100k",
        [
            "CSI",
            "staff_per_1000",
            "beds_per_1000",
            "health_spend_per_capita_usd",
            "avg_length_of_stay_days",
        ],
        cluster_column="country_id",
    )
    model_b = fit_standardized_ols(
        lagged_panel,
        "wait_strain_pct",
        ["staff_per_1000", "vacancy_rate_pct", spend_column],
        fixed_effects=["country_id", "year_quarter"],
        cluster_column="country_id",
    )
    model_c = fit_standardized_ols(
        post,
        "excess_mortality_per_100k",
        ["health_spend_per_capita_usd", "beds_per_1000", "avg_length_of_stay_days"],
        robust_hc3=True,
    )
    return {"standardized_ols": model_a, "within_country": model_b, "between_country": model_c}


def build_resource_proxies(phase_frame: pd.DataFrame) -> pd.DataFrame:
    result = phase_frame[
        [
            "country_id",
            "country_name",
            "who_region",
            "income_group",
            "beds_per_1000",
            "avg_length_of_stay_days",
            "health_spend_per_capita_usd",
        ]
    ].copy()
    result["bed_days_per_1000_proxy"] = (
        result["beds_per_1000"] * result["avg_length_of_stay_days"]
    )
    result["spend_per_bed_day_proxy_usd"] = (
        result["health_spend_per_capita_usd"]
        / (result["bed_days_per_1000_proxy"] / 1000)
    )
    result["bed_days_rank"] = result["bed_days_per_1000_proxy"].rank(
        ascending=False, method="min"
    ).astype(int)
    result["spend_per_bed_day_rank"] = result["spend_per_bed_day_proxy_usd"].rank(
        ascending=False, method="min"
    ).astype(int)
    for column, flag in (
        ("bed_days_per_1000_proxy", "bed_days_outlier"),
        ("spend_per_bed_day_proxy_usd", "spend_per_bed_day_outlier"),
    ):
        q1 = result[column].quantile(0.25)
        q3 = result[column].quantile(0.75)
        spread = q3 - q1
        result[flag] = result[column].lt(q1 - 1.5 * spread) | result[column].gt(
            q3 + 1.5 * spread
        )
    return result


def build_quality_log(
    merged: pd.DataFrame, panel: pd.DataFrame, recovery: pd.DataFrame
) -> pd.DataFrame:
    analytical_fields = [
        "system_id",
        "country_id",
        "year_quarter",
        "population_thousands",
        "pandemic_phase",
        *ANALYSIS_METRICS,
    ]
    rows = [
        {
            "check": "System-quarter rows",
            "observed": f"{len(merged):,}",
            "expected": "5,936",
            "status": "PASS" if len(merged) == 5936 else "REVIEW",
        },
        {
            "check": "Unique countries",
            "observed": str(merged["country_id"].nunique()),
            "expected": "32",
            "status": "PASS" if merged["country_id"].nunique() == 32 else "REVIEW",
        },
        {
            "check": "Unique systems",
            "observed": str(merged["system_id"].nunique()),
            "expected": "212",
            "status": "PASS" if merged["system_id"].nunique() == 212 else "REVIEW",
        },
        {
            "check": "Quarter count",
            "observed": str(merged["year_quarter"].nunique()),
            "expected": "28",
            "status": "PASS" if merged["year_quarter"].nunique() == 28 else "REVIEW",
        },
        {
            "check": "Null analytical input cells",
            "observed": f"{int(merged[analytical_fields].isna().sum().sum()):,}",
            "expected": "0",
            "status": "PASS" if not merged[analytical_fields].isna().any().any() else "REVIEW",
        },
        {
            "check": "Weighted country-quarter rows",
            "observed": f"{len(panel):,}",
            "expected": "896",
            "status": "PASS" if len(panel) == 896 else "REVIEW",
        },
        {
            "check": "ICU back to baseline",
            "observed": f"{int(recovery['icu_back'].sum())}/32",
            "expected": "32/32",
            "status": "PASS" if int(recovery["icu_back"].sum()) == 32 else "REVIEW",
        },
        {
            "check": "ED back to baseline",
            "observed": f"{int(recovery['ed_back'].sum())}/32",
            "expected": "0/32",
            "status": "PASS" if int(recovery["ed_back"].sum()) == 0 else "REVIEW",
        },
        {
            "check": "Workforce provenance nulls",
            "observed": (
                f"workforce_id={int(merged['workforce_id'].isna().sum()):,}; "
                f"survey_year={int(merged['survey_year'].isna().sum()):,}"
            ),
            "expected": "Expected outside annual survey rows",
            "status": "INFO",
        },
        {
            "check": "Unsupported direct measures",
            "observed": "No supply, expiry, procurement, energy, water, waste or throughput fields",
            "expected": "Not assessable directly",
            "status": "LIMITATION",
        },
    ]
    return pd.DataFrame(rows)
