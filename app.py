from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard_analytics import (
    BASELINE_END,
    BASELINE_PHASE,
    BASELINE_START,
    COUNTRY_META,
    DEA_INPUT_LABELS,
    INCOME_COLORS,
    PHASES,
    RECOVERY_INDICATORS,
    add_capacity_strain_index,
    build_annual_workforce,
    build_country_panel,
    build_dea_suite,
    build_driver_models,
    build_phase_summary,
    build_quality_log,
    build_recovery_table,
    build_resource_proxies,
    build_scorecard,
    compute_dea_trend,
    run_dea,
)


st.set_page_config(
    page_title="Healthcare Operations Review",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
    :root { color-scheme: light; }
    .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"],
    [data-testid="stSidebar"],
    [data-testid="stSidebar"] > div,
    [data-testid="stHeader"],
    [data-testid="stToolbar"],
    [data-testid="stDataFrame"],
    [data-testid="stAlert"] {
        background-color: #FFFFFF !important;
        color: #111111 !important;
    }
    div:has(> [role="listbox"]) { background-color: #000000 !important; }
    [role="listbox"],
    [role="listbox"] [role="option"],
    [role="listbox"] [role="option"] * {
        background-color: #000000 !important;
        color: #FFFFFF !important;
    }
    [role="listbox"] [role="option"]:hover,
    [role="listbox"] [role="option"][aria-selected="true"],
    [role="listbox"] [role="option"][data-focused] {
        background-color: #333333 !important;
        color: #FFFFFF !important;
    }
    [data-testid="stMultiSelectTagsContainer"] [data-tag] {
        background-color: #F2F2F2 !important;
        border: 1px solid #D0D0D0 !important;
        color: #111111 !important;
    }
    [data-testid="stMultiSelectTagsContainer"] [data-tag] span,
    [data-testid="stMultiSelectTagsContainer"] [data-tag] button {
        color: #111111 !important;
    }
    h1, h2, h3 {
        color: #111111 !important;
        font-family: 'Helvetica Neue', Arial, sans-serif;
        font-weight: 700;
    }
    .metric-card {
        background-color: #FFFFFF;
        border: 1px solid #E5E5E5;
        padding: 15px;
        border-radius: 8px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.05);
    }
</style>
""",
    unsafe_allow_html=True,
)


PAGES = (
    "Country Scorecard",
    "Recovery View",
    "Strain vs Efficiency",
    "DEA Efficiency",
    "Country Detail",
    "Driver Analysis",
    "Resource Proxies",
    "Methodology",
)

PHASE_COLORS = {
    "Pre-Pandemic": "#0072B2",
    "Acute Pandemic": "#D55E00",
    "Recovery": "#009E73",
    "Post-Pandemic": "#CC79A7",
}

HIGH_RES_CONFIG = {
    "toImageButtonOptions": {
        "format": "png",
        "filename": "health_authority_review",
        "height": 1080,
        "width": 1920,
        "scale": 3,
    }
}


@st.cache_data(show_spinner=False)
def load_data() -> pd.DataFrame:
    return pd.read_csv(Path(__file__).parent / "merged_master_health_performance.csv")


@st.cache_data(show_spinner=False)
def load_workforce_data() -> pd.DataFrame:
    return pd.read_csv(Path(__file__).parent / "workforce.csv")


@st.cache_data(show_spinner=False)
def prepare_analytics(merged: pd.DataFrame):
    panel = build_country_panel(merged)
    panel, pca_weights = add_capacity_strain_index(panel)
    summary = build_phase_summary(panel)
    recovery = build_recovery_table(panel, summary)
    quality_log = build_quality_log(merged, panel, recovery)
    return panel, summary, recovery, pca_weights, quality_log


@st.cache_data(show_spinner=False)
def cached_dea(
    phase_data: pd.DataFrame,
    returns_to_scale: str = "VRS",
    frontier_mode: str = "Pooled",
    super_efficiency: bool = False,
) -> pd.DataFrame:
    return run_dea(
        phase_data,
        returns_to_scale=returns_to_scale,
        frontier_mode=frontier_mode,
        super_efficiency=super_efficiency,
    )


@st.cache_data(show_spinner=False)
def cached_dea_suite(phase_data: pd.DataFrame, frontier_mode: str):
    return build_dea_suite(phase_data, frontier_mode)


@st.cache_data(show_spinner=False)
def cached_dea_trend(panel: pd.DataFrame) -> pd.DataFrame:
    return compute_dea_trend(panel)


@st.cache_data(show_spinner=False)
def cached_annual_workforce(
    workforce: pd.DataFrame, merged: pd.DataFrame, panel: pd.DataFrame
) -> pd.DataFrame:
    return build_annual_workforce(workforce, merged, panel)


def chart_config(filename: str) -> dict:
    config = dict(HIGH_RES_CONFIG)
    config["toImageButtonOptions"] = dict(HIGH_RES_CONFIG["toImageButtonOptions"])
    config["toImageButtonOptions"]["filename"] = filename
    return config


def format_phase(phase: str) -> str:
    return phase


def page_link(label: str, page: str, anchor: str | None = None) -> str:
    target = f"?page={quote(page)}"
    if anchor:
        target += f"#{anchor}"
    return f"[{label}]({target})"


def style_figure(fig: go.Figure, height: int = 520) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        height=height,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color="#111111", family="Arial, sans-serif", size=13),
        margin=dict(l=50, r=30, t=70, b=70),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.2,
            xanchor="left",
            x=0,
            title=None,
        ),
    )
    fig.update_xaxes(showgrid=True, gridcolor="#E8E8E8", zerolinecolor="#BBBBBB")
    fig.update_yaxes(showgrid=True, gridcolor="#E8E8E8", zerolinecolor="#BBBBBB")
    return fig


def add_phase_background(fig: go.Figure) -> go.Figure:
    windows = [
        ("2018-01-01", "2020-04-01", "rgba(0,114,178,0.045)"),
        ("2020-04-01", "2021-10-01", "rgba(213,94,0,0.045)"),
        ("2021-10-01", "2023-01-01", "rgba(0,158,115,0.045)"),
        ("2023-01-01", "2025-01-01", "rgba(204,121,167,0.045)"),
    ]
    for start, end, color in windows:
        fig.add_vrect(
            x0=start,
            x1=end,
            fillcolor=color,
            line_width=0,
            layer="below",
        )
    return fig


def configure_time_axis(fig: go.Figure, frame: pd.DataFrame) -> go.Figure:
    ordered = (
        frame[["quarter_start_date", "year_quarter"]]
        .drop_duplicates()
        .sort_values("quarter_start_date")
    )
    ticks = ordered.iloc[::2]
    fig.update_xaxes(
        title_text="Quarter",
        tickmode="array",
        tickvals=ticks["quarter_start_date"].tolist(),
        ticktext=ticks["year_quarter"].tolist(),
        tickangle=-35,
    )
    return fig


def apply_country_filters(
    metadata: pd.DataFrame,
    regions: list[str],
    incomes: list[str],
    models: list[str],
) -> pd.DataFrame:
    selected = metadata.copy()
    if regions:
        selected = selected[selected["who_region"].isin(regions)]
    if incomes:
        selected = selected[selected["income_group"].isin(incomes)]
    if models:
        selected = selected[selected["healthcare_model"].isin(models)]
    return selected.reset_index(drop=True)


def filtered_phase(summary: pd.DataFrame, phase: str, country_ids: list[int]) -> pd.DataFrame:
    return summary[
        summary["pandemic_phase"].eq(phase)
        & summary["country_id"].isin(country_ids)
    ].copy()


def status_color(value: str) -> str:
    return {
        "Recovered": "background-color: #C6EAD8; color: #123D2A",
        "Partially recovered": "background-color: #FFF0C2; color: #4F3A00",
        "Not recovered": "background-color: #F5D0D0; color: #5B1D1D",
    }.get(value, "")


def gradient_styles(
    values: pd.Series, low_color: str, high_color: str
) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    finite = numeric[np.isfinite(numeric)]
    if finite.empty:
        return pd.Series("", index=values.index)

    low_rgb = np.array([int(low_color[index:index + 2], 16) for index in (1, 3, 5)])
    high_rgb = np.array(
        [int(high_color[index:index + 2], 16) for index in (1, 3, 5)]
    )
    minimum = float(finite.min())
    span = float(finite.max()) - minimum
    styles = []
    for value in numeric:
        if not np.isfinite(value):
            styles.append("")
            continue
        ratio = 0.5 if span == 0 else (float(value) - minimum) / span
        rgb = np.rint(low_rgb + ratio * (high_rgb - low_rgb)).astype(int)
        color = "#" + "".join(f"{channel:02X}" for channel in rgb)
        styles.append(f"background-color: {color}; color: #1B1F23")
    return pd.Series(styles, index=values.index)


def style_scorecard(frame: pd.DataFrame):
    return (
        frame.style
        .apply(
            lambda values: gradient_styles(values, "#D6EAF3", "#F4C9A8"),
            subset=["Current strain (CSI)", "Peak strain (CSI)"],
        )
        .apply(
            lambda values: gradient_styles(values, "#F4C9A8", "#A9D2E3"),
            subset=["DEA efficiency score"],
        )
        .map(status_color, subset=["Recovery status"])
        .format(
            {
                "Current strain (CSI)": "{:.1f}",
                "Peak strain (CSI)": "{:.1f}",
                "DEA efficiency score": "{:.3f}",
                "Selected-phase CSI": "{:.1f}",
            }
        )
    )


def recommendation_panel(
    selected_scorecard: pd.DataFrame,
    recovery: pd.DataFrame,
    phase_summary: pd.DataFrame,
) -> None:
    country_ids = selected_scorecard["country_id"].tolist()
    count = len(country_ids)
    st.subheader("Recommendations")
    if not count:
        st.info("Select at least one country to generate filtered recommendations.")
        return

    recommendations: list[tuple[str, str, str]] = []
    high_strain_low_efficiency = selected_scorecard[
        selected_scorecard["segment"].eq("High strain / low efficiency")
    ]
    all_median = float(selected_scorecard["dea_efficiency"].median())
    if not high_strain_low_efficiency.empty:
        gap = max(
            0.0,
            (all_median - float(high_strain_low_efficiency["dea_efficiency"].median())) * 100,
        )
        recommendations.append(
            (
                f"{len(high_strain_low_efficiency)} of {count} countries are high-strain / low-efficiency; their median VRS score is {gap:.1f} percentage points below the selected-country median.",
                "Compare Post-Pandemic CSI and country-level VRS efficiency; segment boundaries are the 32-country medians.",
                "Strain vs Efficiency",
            )
        )
    else:
        recommendations.append(
            (
                f"0 of {count} countries are in the high-strain / low-efficiency segment.",
                "Segment uses Post-Pandemic population-weighted CSI and VRS efficiency; thresholds are the 32-country medians.",
                "Strain vs Efficiency",
            )
        )

    recovery_subset = recovery[recovery["country_id"].isin(country_ids)]
    high_wait = recovery_subset[
        recovery_subset["wait_post"] > recovery_subset["wait_baseline"] * 1.25
    ]
    recommendations.append(
        (
            f"{len(high_wait)} of {count} countries have Post-Pandemic elective waits more than 25% above their own Pre-Pandemic baseline.",
            "Compare country-level Post mean wait weeks with that country's 2018 Q1-2020 Q1 mean; threshold is 1.25 times baseline.",
            "Recovery View",
        )
    )
    low_ed = recovery_subset[
        recovery_subset["ed_baseline"] - recovery_subset["ed_post"] > 3
    ]
    recommendations.append(
        (
            f"{len(low_ed)} of {count} countries remain more than 3 percentage points below their own baseline for ED visits within 4 hours.",
            "ED recovery threshold is Post mean >= own Pre-Pandemic mean - 3 percentage points.",
            "Recovery View",
        )
    )

    post = phase_summary[
        phase_summary["pandemic_phase"].eq("Post-Pandemic")
        & phase_summary["country_id"].isin(country_ids)
    ]
    shared = post[["vacancy_rate_pct", "CSI"]].dropna()
    rho = (
        float(shared["vacancy_rate_pct"].corr(shared["CSI"], method="spearman"))
        if len(shared) > 1
        else np.nan
    )
    both_above = (
        (shared["vacancy_rate_pct"] > shared["vacancy_rate_pct"].median())
        & (shared["CSI"] > shared["CSI"].median())
    ).sum()
    recommendations.append(
        (
            f"{int(both_above)} of {len(shared)} countries are above the selected-country medians for both vacancy and CSI (Spearman rho={rho:.2f}).",
            "Vacancy is the population-weighted Post-Pandemic mean; CSI is the equal-weight country index. Association is not causation.",
            "Driver Analysis",
        )
    )

    for number, (text, definition, destination) in enumerate(recommendations, start=1):
        anchor = {
            "Strain vs Efficiency": "strain-segments",
            "Recovery View": "recovery-indicators",
            "Driver Analysis": "driver-models",
        }[destination]
        st.markdown(
            f"**{number}. {text}** "
            f"{page_link('Open the related chart or model', destination, anchor)}"
        )
        st.caption(f"Definition: {definition}")


def show_measurement(text: str) -> None:
    with st.expander("How is this measured?"):
        st.markdown(text)


def add_income_line(
    fig: go.Figure,
    frame: pd.DataFrame,
    country_id: int,
    value_column: str,
    income_seen: set[str],
) -> None:
    rows = frame[frame["country_id"].eq(country_id)].sort_values("quarter_start_date")
    if rows.empty:
        return
    name = str(rows["country_name"].iloc[0])
    income = str(rows["income_group"].iloc[0])
    fig.add_trace(
        go.Scatter(
            x=rows["quarter_start_date"],
            y=rows[value_column],
            mode="lines",
            name=income,
            legendgroup=income,
            showlegend=income not in income_seen,
            line=dict(color=INCOME_COLORS.get(income, "#666666"), width=1.6),
            customdata=np.column_stack([rows["year_quarter"], np.repeat(name, len(rows))]),
            hovertemplate=(
                "Country: %{customdata[1]}<br>Quarter: %{customdata[0]}"
                f"<br>{value_column}: %{{y:.2f}}<extra></extra>"
            ),
        )
    )
    income_seen.add(income)


raw = load_data()
workforce_raw = load_workforce_data()
panel, phase_summary, recovery, pca_weights, quality_log = prepare_analytics(raw)
annual_workforce = cached_annual_workforce(workforce_raw, raw, panel)
country_metadata = (
    phase_summary[["country_id", *COUNTRY_META]]
    .drop_duplicates("country_id")
    .sort_values("country_name")
    .reset_index(drop=True)
)

if "dashboard_page" not in st.session_state:
    st.session_state["dashboard_page"] = PAGES[0]
query_page = st.query_params.get("page")
if query_page in PAGES and st.session_state.get("_routed_page") != query_page:
    st.session_state["dashboard_page"] = query_page
    st.session_state["_routed_page"] = query_page

st.title("Healthcare Operations Performance & Recovery Review")
st.markdown(
    "Board-facing country analysis for procurement, capacity, and sustainability decisions. "
    "Country comparisons use population-weighted system averages; regional systems are shown "
    "only for within-country drill-down."
)
st.caption(
    "Fictional dataset | 32 countries | 212 regional systems | 28 quarters | "
    "5,936 system-quarter observations"
)

st.sidebar.header("Review navigation")
page = st.sidebar.radio("Page", PAGES, key="dashboard_page")
st.sidebar.divider()
st.sidebar.header("Country filters")
all_regions = sorted(country_metadata["who_region"].dropna().unique().tolist())
all_incomes = sorted(country_metadata["income_group"].dropna().unique().tolist())
all_models = sorted(country_metadata["healthcare_model"].dropna().unique().tolist())
selected_regions = st.sidebar.multiselect("WHO region", all_regions, key="filter_regions")
selected_incomes = st.sidebar.multiselect("Income group", all_incomes, key="filter_incomes")
selected_models = st.sidebar.multiselect(
    "Healthcare model", all_models, key="filter_healthcare_models"
)
st.sidebar.caption("Empty filters include all categories.")
system_options = sorted(raw["system_name"].dropna().unique().tolist())
selected_systems = st.sidebar.multiselect(
    "Select Health Systems",
    system_options,
    default=[],
    help="Used only on Country Detail. Leave empty to show all systems in the selected country.",
    key="filter_systems",
)
st.sidebar.caption("System selection never changes country-level aggregates or DEA frontiers.")

filtered_countries = apply_country_filters(
    country_metadata, selected_regions, selected_incomes, selected_models
)
filtered_country_ids = filtered_countries["country_id"].astype(int).tolist()
all_country_ids = country_metadata["country_id"].astype(int).tolist()

query_country = st.query_params.get("country")
if query_country:
    if query_country.isdigit() and int(query_country) in all_country_ids:
        if st.session_state.get("_routed_country") != query_country:
            st.session_state["selected_country_id"] = int(query_country)
            st.session_state["_routed_country"] = query_country
    else:
        st.sidebar.warning("The country in the page link is not present in this dataset.")


if page == "Country Scorecard":
    st.header("Country Scorecard")
    phase_context = st.selectbox(
        "Phase context for the additional CSI column",
        PHASES,
        index=PHASES.index("Post-Pandemic"),
        help="Current strain and DEA remain Post-Pandemic; this selector adds a phase-specific CSI and rank.",
    )
    post_phase = filtered_phase(phase_summary, "Post-Pandemic", all_country_ids)
    with st.spinner("Estimating the country-level VRS frontier..."):
        post_dea = cached_dea(post_phase, "VRS", "Pooled")
    scorecard = build_scorecard(
        panel, phase_summary, recovery, post_dea, selected_phase=phase_context
    )
    displayed_scorecard = scorecard[
        scorecard["country_id"].isin(filtered_country_ids)
    ].sort_values("country_name").reset_index(drop=True)
    if displayed_scorecard.empty:
        st.info("The current WHO region, income, and healthcare-model filters return no countries.")
    else:
        score_columns = [
            "country_name",
            "who_region",
            "income_group",
            "healthcare_model",
            "current_strain_csi",
            "peak_strain_csi",
            "recovery_status",
            "dea_efficiency",
            "current_strain_rank",
            "peak_strain_rank",
            "recovery_rank",
            "dea_rank",
            "selected_phase_csi",
            "selected_phase_rank",
            "segment",
        ]
        score_display = displayed_scorecard[score_columns].rename(
            columns={
                "country_name": "Country",
                "who_region": "WHO region",
                "income_group": "Income group",
                "healthcare_model": "Healthcare model",
                "current_strain_csi": "Current strain (CSI)",
                "peak_strain_csi": "Peak strain (CSI)",
                "recovery_status": "Recovery status",
                "dea_efficiency": "DEA efficiency score",
                "current_strain_rank": "Current CSI rank",
                "peak_strain_rank": "Peak CSI rank",
                "recovery_rank": "Recovery rank",
                "dea_rank": "DEA rank",
                "selected_phase_csi": "Selected-phase CSI",
                "selected_phase_rank": "Selected-phase CSI rank",
                "segment": "Segment",
            }
        )
        selection = st.dataframe(
            style_scorecard(score_display),
            width="stretch",
            hide_index=True,
            on_select="rerun",
            selection_mode="single-row",
            key="country_scorecard_table",
            column_config={
                "Current CSI rank": st.column_config.NumberColumn(
                    "Current CSI rank", help="Rank 1 is the highest Post-Pandemic strain."
                ),
                "Peak CSI rank": st.column_config.NumberColumn(
                    "Peak CSI rank", help="Rank 1 is the highest Acute-period quarterly CSI."
                ),
                "Recovery rank": st.column_config.NumberColumn(
                    "Recovery rank", help="Rank 1 has the most indicators back within threshold."
                ),
                "DEA rank": st.column_config.NumberColumn(
                    "DEA rank", help="Rank 1 has the highest Post-Pandemic VRS score."
                ),
            },
        )
        selected_rows = selection.selection.rows
        if selected_rows:
            selected = displayed_scorecard.iloc[int(selected_rows[0])]
            st.session_state["selected_country_id"] = int(selected["country_id"])
            st.query_params["page"] = "Country Detail"
            st.query_params["country"] = str(int(selected["country_id"]))
            st.rerun()

    show_measurement(
        f"""
        - **Country unit and weighting:** each system-quarter value is averaged within country using
          `population_thousands` as the weight. Phase values are the arithmetic mean of the
          country-quarter weighted values in that phase.
        - **Baseline:** each country's own Pre-Pandemic mean, {BASELINE_START} through {BASELINE_END}
          (2018 Q1-2020 Q1 inclusive; 9 quarters).
        - **Current strain:** mean equal-weight CSI across the 8 Post-Pandemic quarters; CSI is a
          0-100 index of four min-max-scaled dimensions (ICU strain, wait strain, ED degradation,
          vacancy), each weighted 25%.
        - **Peak strain:** the highest quarterly CSI during the 6 Acute Pandemic quarters.
        - **Recovery status:** four threshold checks in the Recovery View. Recovered = 4/4;
          Partially recovered = 1-3/4; Not recovered = 0/4.
        - **DEA:** input-oriented country-level VRS score using four inputs and three outputs;
          see DEA Efficiency for the full specification.
        - **Ranks:** CSI ranks are descending (rank 1 = highest strain); recovery and DEA ranks are
          descending (rank 1 = most recovered / most efficient). Segment labels use medians across
          all 32 countries and the Post-Pandemic CSI/DEA values.
        - The phase control changes only the additional selected-phase CSI and its rank.
        """
    )

    st.divider()
    recommendation_panel(
        displayed_scorecard,
        recovery[recovery["country_id"].isin(filtered_country_ids)],
        phase_summary,
    )


elif page == "Recovery View":
    st.header("Recovery View")
    recovery_view = recovery[
        recovery["country_id"].isin(filtered_country_ids)
    ].copy()
    if recovery_view.empty:
        st.info("The current country filters return no countries.")
    else:
        st.markdown(
            f"Each country's own baseline is the population-weighted mean over "
            f"**2018 Q1-2020 Q1 ({BASELINE_START} through {BASELINE_END}, inclusive)**. "
            "Post-Pandemic values are the mean of 2023 Q1-2024 Q4."
        )
        metric_columns = st.columns(4)
        for column, (indicator, details) in zip(
            metric_columns, RECOVERY_INDICATORS.items()
        ):
            back_count = int(recovery_view[f"{indicator}_back"].sum())
            with column:
                st.metric(
                    f"{details['label']} back to baseline",
                    f"{back_count} of {len(recovery_view)}",
                )
                st.caption(details["tolerance"])

        st.markdown('<a id="recovery-indicators"></a>', unsafe_allow_html=True)
        tabs = st.tabs(
            [details["label"] for details in RECOVERY_INDICATORS.values()]
        )
        for tab, (indicator, details) in zip(tabs, RECOVERY_INDICATORS.items()):
            with tab:
                figure = go.Figure()
                income_seen: set[str] = set()
                for _, row in recovery_view.sort_values("country_name").iterrows():
                    income = str(row["income_group"])
                    figure.add_trace(
                        go.Scatter(
                            x=["Pre baseline", "Acute mean", "Post mean"],
                            y=[
                                row[f"{indicator}_baseline"],
                                row[f"{indicator}_acute"],
                                row[f"{indicator}_post"],
                            ],
                            mode="lines+markers",
                            name=income,
                            legendgroup=income,
                            showlegend=income not in income_seen,
                            line=dict(
                                color=INCOME_COLORS.get(income, "#666666"),
                                width=1.5,
                            ),
                            marker=dict(size=7),
                            customdata=np.repeat(
                                [[row["country_name"], income]], 3, axis=0
                            ),
                            hovertemplate=(
                                "Country: %{customdata[0]}<br>"
                                "Income group: %{customdata[1]}<br>"
                                "Period: %{x}<br>Value: %{y:.2f}<extra></extra>"
                            ),
                        )
                    )
                    income_seen.add(income)
                style_figure(figure, height=510)
                figure.update_layout(
                    title=f"{details['label']}: baseline, Acute, and Post-Pandemic",
                    xaxis_title="Comparison period",
                    yaxis_title=f"{details['label']} ({details['unit']})",
                    legend_title="Income group",
                )
                st.plotly_chart(
                    figure,
                    width="stretch",
                    config=chart_config(f"recovery_{indicator}"),
                )
                show_measurement(
                    f"""
                    - Each plotted value is a country's population-weighted country-quarter mean,
                      averaged over the indicated phase; baseline is its own {BASELINE_START} to
                      {BASELINE_END} Pre-Pandemic mean.
                    - Acute is 2020 Q2-2021 Q3; Post-Pandemic is 2023 Q1-2024 Q4.
                    - Back-to-baseline rule: **{details['tolerance']}**.
                    - Return time is the number of quarter steps after that country's worst Acute
                      quarter until its first quarter meeting the same threshold. A blank value
                      means the threshold was not reached by 2024 Q4.
                    - Lines show each country separately; they are not pooled averages.
                    """
                )

        recovery_columns = [
            "country_name",
            "income_group",
            "icu_baseline",
            "icu_acute",
            "icu_post",
            "icu_back",
            "icu_quarters_to_return",
            "ed_baseline",
            "ed_acute",
            "ed_post",
            "ed_back",
            "ed_quarters_to_return",
            "wait_baseline",
            "wait_acute",
            "wait_post",
            "wait_back",
            "wait_quarters_to_return",
            "excess_baseline",
            "excess_acute",
            "excess_post",
            "excess_back",
            "excess_quarters_to_return",
            "indicators_back",
            "recovery_status",
        ]
        st.subheader("Country-by-country recovery and return time")
        st.dataframe(
            recovery_view[recovery_columns].sort_values("country_name"),
            width="stretch",
            hide_index=True,
            column_config={
                "icu_quarters_to_return": st.column_config.NumberColumn(
                    "ICU quarters to return", format="%.0f"
                ),
                "ed_quarters_to_return": st.column_config.NumberColumn(
                    "ED quarters to return", format="%.0f"
                ),
                "wait_quarters_to_return": st.column_config.NumberColumn(
                    "Wait quarters to return", format="%.0f"
                ),
                "excess_quarters_to_return": st.column_config.NumberColumn(
                    "Mortality quarters to return", format="%.0f"
                ),
            },
        )
        show_measurement(
            """
            Recovery counts use the same four thresholds shown above. A country's status is
            Recovered only when all 4 indicators meet threshold; Partially recovered means 1-3;
            Not recovered means none. ICU tolerance is +2 percentage points, ED is -3 points,
            elective wait is +10% relative to its own baseline, and excess mortality is at most
            5 per 100k. Return time is counted from each indicator's own worst Acute quarter.
            """
        )


elif page == "Strain vs Efficiency":
    st.header("Strain vs Efficiency and Trends")
    context_phase = st.selectbox(
        "Phase for segment chart",
        PHASES,
        index=PHASES.index("Post-Pandemic"),
        key="segment_phase",
    )
    country_panel = panel[panel["country_id"].isin(filtered_country_ids)].copy()
    if country_panel.empty:
        st.info("The current country filters return no countries.")
    else:
        with st.spinner("Computing country-level quarterly DEA scores for the trend chart..."):
            dea_trend = cached_dea_trend(panel)
        displayed_ids = filtered_country_ids

        col_csi, col_dea = st.columns(2)
        with col_csi:
            fig_csi = go.Figure()
            seen_income: set[str] = set()
            for country_id in displayed_ids:
                add_income_line(fig_csi, country_panel, country_id, "CSI", seen_income)
            add_phase_background(fig_csi)
            configure_time_axis(fig_csi, country_panel)
            style_figure(fig_csi, height=540)
            fig_csi.update_layout(
                title="Country Capacity Strain Index over 28 quarters",
                yaxis_title="CSI (0-100 index)",
                legend_title="Income group",
            )
            st.plotly_chart(
                fig_csi,
                width="stretch",
                config=chart_config("country_csi_trend"),
            )
            show_measurement(
                """
                Each quarter is first population-weighted from regional systems to country.
                CSI is the equal-weight mean of four 0-1 min-max-scaled components, multiplied
                by 100: ICU occupancy above own baseline, elective wait relative to own baseline,
                ED 4-hour performance below own baseline, and staff vacancy. The baseline is the
                country's own 2018 Q1-2020 Q1 mean. All four phase bands are shaded. System
                selection does not change this country-level series.
                """
            )
        with col_dea:
            fig_dea = go.Figure()
            dea_filtered = dea_trend[dea_trend["country_id"].isin(displayed_ids)].copy()
            seen_income = set()
            for country_id in displayed_ids:
                rows = dea_filtered[
                    dea_filtered["country_id"].eq(country_id)
                ].sort_values("quarter_start_date")
                if rows.empty:
                    continue
                income = str(rows["income_group"].iloc[0])
                country_name = str(rows["country_name"].iloc[0])
                fig_dea.add_trace(
                    go.Scatter(
                        x=rows["quarter_start_date"],
                        y=rows["dea_score"],
                        mode="lines",
                        name=income,
                        legendgroup=income,
                        showlegend=income not in seen_income,
                        line=dict(
                            color=INCOME_COLORS.get(income, "#666666"), width=1.6
                        ),
                        customdata=np.column_stack([rows["year_quarter"], np.repeat(country_name, len(rows))]),
                        hovertemplate=(
                            "Country: %{customdata[1]}<br>Quarter: %{customdata[0]}"
                            "<br>VRS efficiency: %{y:.3f}<extra></extra>"
                        ),
                    )
                )
                seen_income.add(income)
            add_phase_background(fig_dea)
            configure_time_axis(fig_dea, dea_filtered)
            style_figure(fig_dea, height=540)
            fig_dea.update_layout(
                title="Country-level DEA VRS efficiency over 28 quarters",
                yaxis_title="Input-oriented efficiency score (0-1)",
                legend_title="Income group",
            )
            st.plotly_chart(
                fig_dea,
                width="stretch",
                config=chart_config("country_dea_trend"),
            )
            show_measurement(
                """
                Each quarter has 32 country DMUs. Inputs are health spend per capita, beds per
                1,000, and combined doctors plus nurses per 1,000. Outputs are ED 4-hour rate,
                inverse elective wait (1/weeks), and survival proxy (1000 - mortality per 1,000).
                This is input-oriented VRS, pooled across income groups, with the same model
                re-estimated for each quarter. Scores near 1 are on that quarter's frontier.
                """
            )
        st.caption(
            "Lines are country-level values. Subtle bands mark Pre-Pandemic, Acute Pandemic, "
            "Recovery, and Post-Pandemic periods."
        )

        st.markdown('<a id="strain-segments"></a>', unsafe_allow_html=True)
        st.subheader(f"Country segments: {format_phase(context_phase)}")
        segment_data = filtered_phase(phase_summary, context_phase, filtered_country_ids)
        segment_dea = cached_dea(segment_data, "VRS", "Pooled")
        segment_data = segment_data.merge(
            segment_dea[["country_id", "dea_score"]], on="country_id", validate="one_to_one"
        )
        median_csi = float(segment_data["CSI"].median())
        median_efficiency = float(segment_data["dea_score"].median())
        segment_data["segment"] = np.select(
            [
                (segment_data["CSI"] >= median_csi)
                & (segment_data["dea_score"] < median_efficiency),
                (segment_data["CSI"] < median_csi)
                & (segment_data["dea_score"] >= median_efficiency),
                (segment_data["CSI"] >= median_csi)
                & (segment_data["dea_score"] >= median_efficiency),
            ],
            [
                "High strain / low efficiency",
                "Low strain / high efficiency",
                "High strain / high efficiency",
            ],
            default="Low strain / low efficiency",
        )
        fig_segment = px.scatter(
            segment_data,
            x="CSI",
            y="dea_score",
            color="income_group",
            color_discrete_map=INCOME_COLORS,
            hover_name="country_name",
            hover_data={
                "income_group": True,
                "CSI": ":.2f",
                "dea_score": ":.3f",
                "segment": True,
            },
            labels={
                "CSI": f"{context_phase} CSI (0-100)",
                "dea_score": "Country VRS efficiency score",
                "income_group": "Income group",
            },
            title=f"Strain vs VRS efficiency by country - {context_phase}",
        )
        fig_segment.update_traces(marker=dict(size=13, line=dict(width=1, color="#FFFFFF")))
        fig_segment.add_vline(x=median_csi, line_dash="dash", line_color="#555555")
        fig_segment.add_hline(y=median_efficiency, line_dash="dash", line_color="#555555")
        x_span = max(float(segment_data["CSI"].max() - segment_data["CSI"].min()), 1)
        y_span = max(
            float(segment_data["dea_score"].max() - segment_data["dea_score"].min()),
            0.02,
        )
        for x, y, label in [
            (
                median_csi + 0.25 * x_span,
                median_efficiency - 0.24 * y_span,
                "High strain / low efficiency<br>Fix the system before adding capacity",
            ),
            (
                median_csi - 0.25 * x_span,
                median_efficiency + 0.24 * y_span,
                "Low strain / high efficiency<br>Benchmark",
            ),
            (
                median_csi + 0.25 * x_span,
                median_efficiency + 0.24 * y_span,
                "High strain / high efficiency<br>Protect effective capacity",
            ),
            (
                median_csi - 0.25 * x_span,
                median_efficiency - 0.24 * y_span,
                "Low strain / low efficiency<br>Target operational improvement",
            ),
        ]:
            fig_segment.add_annotation(
                x=x,
                y=y,
                text=label,
                showarrow=False,
                font=dict(size=10, color="#333333"),
                bgcolor="rgba(255,255,255,0.75)",
            )
        style_figure(fig_segment, height=660)
        fig_segment.update_layout(
            xaxis_title=f"{context_phase} CSI (0-100; higher = greater strain)",
            yaxis_title="Input-oriented VRS efficiency (0-1; higher = more efficient)",
            legend_title="Income group",
        )
        st.plotly_chart(
            fig_segment,
            width="stretch",
            config=chart_config("country_strain_efficiency_segments"),
        )
        show_measurement(
            f"""
            One point per country. X is the population-weighted phase mean of the 0-100 equal-weight
            CSI. Y is input-oriented VRS DEA estimated for 32 country DMUs using that phase's
            country means. Dashed lines are the medians among the countries currently displayed.
            Income group colours use a colour-blind-safe palette. DEA inputs are {', '.join(DEA_INPUT_LABELS)};
            outputs are ED 4-hour rate, inverse elective wait, and survival proxy.
            """
        )

        st.subheader("Country strain vs excess mortality")
        bubble_phases = st.multiselect(
            "Pandemic phases in bubble chart",
            PHASES,
            default=list(PHASES),
            key="bubble_phases",
        )
        bubble_data = phase_summary[
            phase_summary["country_id"].isin(filtered_country_ids)
            & phase_summary["pandemic_phase"].isin(bubble_phases)
        ].copy()
        if bubble_data.empty:
            st.info("Select at least one phase to display the country bubble chart.")
        else:
            fig_bubble = px.scatter(
                bubble_data,
                x="CSI",
                y="excess_mortality_per_100k",
                size="health_spend_per_capita_usd",
                color="pandemic_phase",
                color_discrete_map=PHASE_COLORS,
                hover_name="country_name",
                hover_data={
                    "income_group": True,
                    "pandemic_phase": True,
                    "CSI": ":.2f",
                    "excess_mortality_per_100k": ":.2f",
                    "health_spend_per_capita_usd": ":,.0f",
                },
                size_max=34,
                labels={
                    "CSI": "Country-phase CSI (0-100)",
                    "excess_mortality_per_100k": "Excess mortality (per 100k)",
                    "health_spend_per_capita_usd": "Health spend per capita (USD; bubble size)",
                    "pandemic_phase": "Pandemic phase",
                },
                title="Country-phase strain vs excess mortality (one bubble per country and phase)",
            )
            style_figure(fig_bubble, height=640)
            fig_bubble.update_layout(legend_title="Pandemic phase")
            st.plotly_chart(
                fig_bubble,
                width="stretch",
                config=chart_config("country_strain_mortality_bubbles"),
            )
            st.caption(
                "Strain and excess mortality both rise during the Acute phase, so the correlation "
                "partly reflects shared timing; association is not causation. Bubble size mostly "
                "separates rich from poor countries because spend per capita is mostly a country-level trait."
            )
            show_measurement(
                """
                Each bubble is one country-phase mean. First, system values are population-weighted
                to country for each quarter; those quarter values are then averaged within phase.
                X is equal-weight CSI (0-100), Y is excess deaths per 100,000, and size is health
                spend per capita in USD. Colour is pandemic phase; the income-group filter is in
                the sidebar. Spend is predominantly a between-country trait, not a changing
                within-country resource measure.
                """
            )


elif page == "DEA Efficiency":
    st.header("Country-level Data Envelopment Analysis")
    dea_phase_name = st.selectbox(
        "DEA comparison phase",
        PHASES,
        index=PHASES.index("Post-Pandemic"),
        key="dea_phase",
    )
    frontier_mode = st.radio(
        "Reference frontier",
        ["Pooled", "Within income group"],
        horizontal=True,
        help="Within-income frontiers benchmark countries only against countries in the same income group.",
        key="dea_frontier_mode",
    )
    dea_phase_data = filtered_phase(phase_summary, dea_phase_name, all_country_ids)
    if frontier_mode == "Pooled":
        st.warning(
            "The pooled frontier mostly reflects income level because spend ranges from about "
            "$23 to $14,000 per capita. Compare with the within-income-group frontier before interpreting ranks."
        )
    else:
        st.info(
            "Efficiency levels are relative to separate income-group frontiers; do not compare "
            "scores across income groups as if they shared one benchmark."
        )
    with st.spinner("Estimating VRS, CRS, and super-efficiency frontiers..."):
        vrs, crs, super_vrs = cached_dea_suite(dea_phase_data, frontier_mode)

    comparison = vrs[
        [
            "country_id",
            "country_name",
            "income_group",
            "dea_score",
            "frontier",
            "peers",
            "spend_gap_pct",
            "peer_mix_spend_usd",
        ]
    ].rename(
        columns={
            "dea_score": "VRS efficiency",
            "frontier": "VRS frontier",
            "peers": "Reference peers (lambda weights)",
            "spend_gap_pct": "Peer spend gap (%)",
            "peer_mix_spend_usd": "Peer-mix spend (USD/person)",
        }
    )
    comparison = comparison.merge(
        crs[["country_id", "dea_score"]].rename(columns={"dea_score": "CRS efficiency"}),
        on="country_id",
        validate="one_to_one",
    ).merge(
        super_vrs[
            ["country_id", "super_efficiency", "super_eff_feasible"]
        ],
        on="country_id",
        validate="one_to_one",
    )
    visible_dea = comparison[comparison["country_id"].isin(filtered_country_ids)].copy()
    if visible_dea.empty:
        st.info("The current country filters return no countries.")
    else:
        vrs_frontier = visible_dea[visible_dea["VRS frontier"]]
        st.subheader("Frontier countries")
        st.write(
            ", ".join(vrs_frontier["country_name"].tolist())
            if not vrs_frontier.empty
            else "No frontier countries in the current country filter."
        )

        fig_compare = px.scatter(
            visible_dea,
            x="VRS efficiency",
            y="CRS efficiency",
            color="income_group",
            color_discrete_map=INCOME_COLORS,
            hover_name="country_name",
            hover_data={
                "VRS efficiency": ":.3f",
                "CRS efficiency": ":.3f",
                "income_group": True,
            },
            labels={
                "VRS efficiency": "VRS efficiency (0-1)",
                "CRS efficiency": "CRS efficiency (0-1)",
                "income_group": "Income group",
            },
            title=f"VRS vs CRS sensitivity - {dea_phase_name}",
        )
        fig_compare.add_shape(
            type="line",
            x0=0,
            y0=0,
            x1=1,
            y1=1,
            line=dict(color="#555555", dash="dash"),
        )
        style_figure(fig_compare, height=560)
        fig_compare.update_layout(legend_title="Income group")
        st.plotly_chart(
            fig_compare,
            width="stretch",
            config=chart_config("dea_vrs_crs_sensitivity"),
        )
        show_measurement(
            f"""
            Country is the DMU; there are 32 DMUs per selected phase. Input-oriented DEA minimizes
            proportional input use while holding outputs at least at observed levels. VRS is the
            main variable-returns-to-scale model; CRS is the constant-returns sensitivity check.
            Inputs: {', '.join(DEA_INPUT_LABELS)}. Outputs: ED 4-hour rate, 1/elective-wait weeks,
            and 1000 - mortality per 1,000 (survival proxy). The plotted diagonal is equality.
            """
        )

        joined = vrs[["country_id", "dea_score"]].merge(
            crs[["country_id", "dea_score"]],
            on="country_id",
            suffixes=("_vrs", "_crs"),
        ).merge(
            super_vrs[["country_id", "super_efficiency", "super_eff_feasible"]],
            on="country_id",
        )
        joined = joined[joined["country_id"].isin(filtered_country_ids)]
        if len(joined) > 1:
            spearman = joined["dea_score_vrs"].corr(
                joined["dea_score_crs"], method="spearman"
            )
            top_vrs = set(
                joined.nlargest(5, "dea_score_vrs")["country_id"].astype(int)
            )
            top_crs = set(
                joined.nlargest(5, "dea_score_crs")["country_id"].astype(int)
            )
            bottom_vrs = set(
                joined.nsmallest(5, "dea_score_vrs")["country_id"].astype(int)
            )
            bottom_crs = set(
                joined.nsmallest(5, "dea_score_crs")["country_id"].astype(int)
            )
            feasible_super = joined[joined["super_eff_feasible"]]
            top_super_overlap = (
                len(
                    set(feasible_super.nlargest(5, "super_efficiency")["country_id"])
                    & set(joined.nlargest(5, "dea_score_vrs")["country_id"])
                )
                if len(feasible_super) >= 5
                else 0
            )
            bottom_super_overlap = (
                len(
                    set(feasible_super.nsmallest(5, "super_efficiency")["country_id"])
                    & set(joined.nsmallest(5, "dea_score_vrs")["country_id"])
                )
                if len(feasible_super) >= 5
                else 0
            )
            st.subheader("Rank robustness")
            st.write(
                f"VRS vs CRS Spearman rank correlation: **{spearman:.2f}**. "
                f"Top-five overlap: **{len(top_vrs & top_crs)}/5**; "
                f"bottom-five overlap: **{len(bottom_vrs & bottom_crs)}/5**. "
                f"VRS vs super-efficiency top-five overlap: **{top_super_overlap}/5**; "
                f"bottom-five overlap: **{bottom_super_overlap}/5** "
                f"({int(feasible_super['super_eff_feasible'].sum())} super-efficiency cases feasible)."
            )

        st.subheader("Country scores, peers, and spend gap")
        table_columns = [
            "country_name",
            "income_group",
            "VRS efficiency",
            "CRS efficiency",
            "super_efficiency",
            "VRS frontier",
            "Reference peers (lambda weights)",
            "Peer spend gap (%)",
        ]
        st.dataframe(
            visible_dea[table_columns].sort_values(
                ["VRS efficiency", "country_name"], ascending=[False, True]
            ),
            width="stretch",
            hide_index=True,
            column_config={
                "VRS efficiency": st.column_config.NumberColumn(format="%.3f"),
                "CRS efficiency": st.column_config.NumberColumn(format="%.3f"),
                "super_efficiency": st.column_config.NumberColumn(format="%.3f"),
                "Peer spend gap (%)": st.column_config.NumberColumn(format="%.1f"),
            },
        )
        st.caption(
            "Peer spend gap compares a country's spend per capita with the DEA lambda-weighted "
            "peer mix. It is not a spend-only optimization or a procurement savings forecast."
        )
        show_measurement(
            """
            Peer weights (lambda) are the reference mix selected by the DEA linear program.
            Peer spend gap (%) = max(0, (country spend - lambda-weighted peer spend) /
            country spend x 100). This is a descriptive input gap for peers that meet or exceed
            the country outputs, not a forecast of realizable savings. Super-efficiency removes
            the evaluated country from its reference set; infeasible cases are marked unavailable.
            Rank stability compares the top/bottom five for VRS, CRS, and feasible VRS
            super-efficiency within the displayed sample.
            """
        )


elif page == "Country Detail":
    st.header("Country Detail")
    available = filtered_countries.copy()
    if available.empty:
        st.info("The current country filters return no country to display.")
    else:
        available_names = available["country_name"].tolist()
        id_to_name = dict(
            zip(available["country_id"].astype(int), available["country_name"])
        )
        desired_id = st.session_state.get("selected_country_id")
        if desired_id not in id_to_name:
            desired_id = int(available["country_id"].iloc[0])
        desired_name = id_to_name[int(desired_id)]
        current_name = st.session_state.get("country_detail_name")
        if current_name not in available_names:
            st.session_state["country_detail_name"] = desired_name
        selected_name = st.selectbox(
            "Country",
            available_names,
            key="country_detail_name",
        )
        country_id = int(
            available.loc[available["country_name"].eq(selected_name), "country_id"].iloc[0]
        )
        st.session_state["selected_country_id"] = country_id
        country_info = available[available["country_id"].eq(country_id)].iloc[0]
        st.subheader(
            f"{country_info['country_name']} - {country_info['who_region']} / "
            f"{country_info['income_group']} / {country_info['healthcare_model']}"
        )

        post_summary = phase_summary[
            phase_summary["pandemic_phase"].eq("Post-Pandemic")
            & phase_summary["country_id"].eq(country_id)
        ]
        country_dea = cached_dea(
            filtered_phase(phase_summary, "Post-Pandemic", all_country_ids),
            "VRS",
            "Pooled",
        )
        country_efficiency = float(
            country_dea.loc[country_dea["country_id"].eq(country_id), "dea_score"].iloc[0]
        )
        score_row = post_summary.iloc[0]
        kpi_cols = st.columns(4)
        kpi_cols[0].metric("Post-Pandemic CSI", f"{score_row['CSI']:.1f}")
        kpi_cols[1].metric("Post-Pandemic VRS efficiency", f"{country_efficiency:.3f}")
        kpi_cols[2].metric(
            "Post excess mortality",
            f"{score_row['excess_mortality_per_100k']:.1f} per 100k",
        )
        recovery_row = recovery[recovery["country_id"].eq(country_id)].iloc[0]
        kpi_cols[3].metric(
            "Recovery status",
            str(recovery_row["recovery_status"]),
            f"{int(recovery_row['indicators_back'])} of 4 indicators within threshold",
        )
        st.caption(
            "CSI is the mean of the eight Post-Pandemic quarterly country scores; DEA is a "
            "Post-Pandemic country-phase VRS score; excess mortality is deaths per 100,000."
        )

        country_series = panel[panel["country_id"].eq(country_id)].sort_values(
            "quarter_start_date"
        )
        country_specs = [
            ("CSI", "CSI", "0-100 index"),
            ("icu_occupancy_pct", "ICU occupancy", "%"),
            ("ed_4hr_pct", "ED within 4 hours", "%"),
            ("elective_wait_weeks", "Elective wait", "weeks"),
            ("excess_mortality_per_100k", "Excess mortality", "per 100k"),
        ]
        tabs = st.tabs([item[1] for item in country_specs])
        baseline_columns = {
            "icu_occupancy_pct": "baseline_icu_occupancy_pct",
            "ed_4hr_pct": "baseline_ed_4hr_pct",
            "elective_wait_weeks": "baseline_elective_wait_weeks",
            "excess_mortality_per_100k": "baseline_excess_mortality_per_100k",
        }
        for tab, (metric, label, unit) in zip(tabs, country_specs):
            with tab:
                if metric == "CSI":
                    baseline_value = float(
                        country_series.loc[
                            country_series["pandemic_phase"].eq(BASELINE_PHASE), "CSI"
                        ].mean()
                    )
                else:
                    baseline_value = float(country_series[baseline_columns[metric]].iloc[0])
                figure = go.Figure()
                figure.add_trace(
                    go.Scatter(
                        x=country_series["quarter_start_date"],
                        y=country_series[metric],
                        mode="lines+markers",
                        name=label,
                        line=dict(color="#0072B2", width=2.5),
                        marker=dict(size=6),
                        customdata=country_series["year_quarter"],
                        hovertemplate=(
                            "Quarter: %{customdata}<br>"
                            f"{label}: %{{y:.2f}} {unit}<extra></extra>"
                        ),
                    )
                )
                figure.add_hline(
                    y=baseline_value,
                    line_dash="dash",
                    line_color="#D55E00",
                    annotation_text="Own Pre-Pandemic baseline",
                    annotation_position="top left",
                )
                add_phase_background(figure)
                configure_time_axis(figure, country_series)
                style_figure(figure, height=480)
                figure.update_layout(
                    title=f"{label} over 28 quarters",
                    yaxis_title=f"{label} ({unit})",
                    showlegend=False,
                )
                st.plotly_chart(
                    figure,
                    width="stretch",
                    config=chart_config(f"country_{country_id}_{metric}"),
                )
                show_measurement(
                    f"""
                    Each quarter is the population-weighted average across this country's regional
                    systems. The dashed line is this country's own 9-quarter Pre-Pandemic mean,
                    2018 Q1-2020 Q1 inclusive. CSI is the equal-weight four-component min-max
                    index (0-100); {label} is reported in {unit}. Background bands show the four
                    pandemic phases. These are quarterly proxies; no throughput counts are available.
                    """
                )

        with st.spinner("Loading country-level quarterly DEA scores..."):
            dea_trend = cached_dea_trend(panel)
        country_dea_trend = dea_trend[
            dea_trend["country_id"].eq(country_id)
        ].sort_values("quarter_start_date")
        fig_country_dea = go.Figure()
        fig_country_dea.add_trace(
            go.Scatter(
                x=country_dea_trend["quarter_start_date"],
                y=country_dea_trend["dea_score"],
                mode="lines+markers",
                name="Country VRS score",
                line=dict(color="#009E73", width=2.5),
                marker=dict(size=6),
                customdata=country_dea_trend["year_quarter"],
                hovertemplate="Quarter: %{customdata}<br>VRS score: %{y:.3f}<extra></extra>",
            )
        )
        add_phase_background(fig_country_dea)
        configure_time_axis(fig_country_dea, country_dea_trend)
        style_figure(fig_country_dea, height=470)
        fig_country_dea.update_layout(
            title="Country DEA VRS efficiency trend",
            yaxis_title="Input-oriented VRS score (0-1)",
            showlegend=False,
        )
        st.plotly_chart(
            fig_country_dea,
            width="stretch",
            config=chart_config(f"country_{country_id}_dea_trend"),
        )
        show_measurement(
            """
            At each quarter, the country is one of 32 DMUs. The input-oriented VRS model uses
            spend, beds, doctors, and nurses as inputs, and ED 4-hour rate, inverse wait, and
            survival proxy as outputs. The frontier is pooled across income groups and re-fitted
            each quarter; scores are relative to that quarter's country set.
            """
        )

        st.subheader("Annual workforce survey")
        st.caption(
            "Annual data only; this panel uses the original annual survey rows, not quarterly "
            "forward/back-filled workforce values."
        )
        country_workforce = annual_workforce[
            annual_workforce["country_id"].eq(country_id)
        ].sort_values("year")
        workforce_labels = {
            "doctors_per_1000": ("Doctors per 1,000", "per 1,000 people"),
            "nurses_per_1000": ("Nurses per 1,000", "per 1,000 people"),
            "vacancy_rate_pct": ("Vacancy rate", "%"),
            "burnout_index": ("Burnout index", "index points"),
            "international_recruit_pct": ("International recruitment", "%"),
        }
        workforce_tabs = st.tabs(
            [label for label, _ in workforce_labels.values()]
        )
        for tab, (metric, (label, unit)) in zip(
            workforce_tabs, workforce_labels.items()
        ):
            with tab:
                figure = px.line(
                    country_workforce,
                    x="year",
                    y=metric,
                    markers=True,
                    title=f"{label} - annual survey",
                    labels={"year": "Survey year", metric: f"{label} ({unit})"},
                )
                style_figure(figure, height=400)
                figure.update_layout(showlegend=False)
                st.plotly_chart(
                    figure,
                    width="stretch",
                    config=chart_config(f"country_{country_id}_workforce_{metric}"),
                )
                show_measurement(
                    f"""
                    Original annual survey observations only. Values are population-weighted
                    averages of regional systems within the country for each survey year;
                    unit is {unit}. No quarterly interpolation or backward fill is used here.
                    """
                )

        st.subheader("Regional systems within this country")
        country_system_rows = raw[raw["country_id"].eq(country_id)].copy()
        if selected_systems:
            country_system_rows = country_system_rows[
                country_system_rows["system_name"].isin(selected_systems)
            ]
        if country_system_rows.empty:
            st.info("No selected health systems belong to this country.")
        else:
            system_spread = (
                country_system_rows[
                    country_system_rows["pandemic_phase"].eq("Post-Pandemic")
                ]
                .groupby(
                    ["system_id", "system_name", "area_type", "population_thousands"],
                    as_index=False,
                    dropna=False,
                )
                .agg(system_strain_csi=("CSI", "mean"))
                .sort_values("system_strain_csi")
            )
            if not system_spread.empty:
                best_system = system_spread.iloc[0]
                worst_system = system_spread.iloc[-1]
                st.caption(
                    f"Within-country Post-Pandemic system CSI range: "
                    f"{best_system['system_strain_csi']:.2f} ({best_system['system_name']}) "
                    f"to {worst_system['system_strain_csi']:.2f} ({worst_system['system_name']})."
                )
            st.dataframe(system_spread, width="stretch", hide_index=True)
            show_measurement(
                """
                Each row is a regional system in the selected country. Strain is the arithmetic
                mean of the existing system-level CSI over its Post-Pandemic quarters, used only
                for within-country drill-down. It is not used in the country scorecard or country
                comparisons. Empty system selection shows every regional system in this country.
                """
            )


elif page == "Driver Analysis":
    st.header("Driver Analysis")
    spend_lag = st.slider(
        "Lagged spend input for the within-country model (quarters)",
        min_value=0,
        max_value=4,
        value=0,
        help="0 = contemporaneous; 1-4 = spend from that many quarters earlier.",
    )
    with st.spinner("Estimating standardized country-level models and robust confidence intervals..."):
        models = build_driver_models(panel, phase_summary, spend_lag)
    model_a = models["standardized_ols"]
    term_labels = {
        "CSI": "Capacity Strain Index",
        "staff_per_1000": "Doctors + nurses per 1,000",
        "beds_per_1000": "Beds per 1,000",
        "health_spend_per_capita_usd": "Health spend per capita",
        "avg_length_of_stay_days": "Average length of stay",
        "vacancy_rate_pct": "Vacancy rate",
        f"spend_lag_{spend_lag}q": f"Spend lag {spend_lag} quarter(s)",
    }
    st.markdown('<a id="driver-models"></a>', unsafe_allow_html=True)
    coefficient_data = model_a["terms"].copy()
    coefficient_data["label"] = coefficient_data["predictor"].map(term_labels)
    fig_coef = go.Figure()
    fig_coef.add_trace(
        go.Scatter(
            x=coefficient_data["beta"],
            y=coefficient_data["label"],
            mode="markers",
            marker=dict(color="#0072B2", size=11),
            error_x=dict(
                type="data",
                symmetric=False,
                array=coefficient_data["ci_high"] - coefficient_data["beta"],
                arrayminus=coefficient_data["beta"] - coefficient_data["ci_low"],
                color="#333333",
                thickness=1.5,
                width=4,
            ),
            customdata=np.column_stack(
                [
                    coefficient_data["ci_low"],
                    coefficient_data["ci_high"],
                ]
            ),
            hovertemplate=(
                "%{y}<br>Standardized beta: %{x:.3f}"
                "<br>95% CI: %{customdata[0]:.3f} to %{customdata[1]:.3f}<extra></extra>"
            ),
        )
    )
    fig_coef.add_vline(x=0, line_dash="dash", line_color="#555555")
    style_figure(fig_coef, height=480)
    fig_coef.update_layout(
        title=(
            f"Country-level standardized OLS: excess mortality "
            f"(N={model_a['n']:,}, R²={model_a['r_squared']:.3f})"
        ),
        xaxis_title="Standard deviations of excess mortality per 1-SD predictor",
        yaxis_title="Predictor",
        showlegend=False,
    )
    st.plotly_chart(
        fig_coef,
        width="stretch",
        config=chart_config("country_driver_coefficients"),
    )
    show_measurement(
        f"""
        **Outcome:** excess mortality per 100,000, standardized to mean 0 and SD 1.
        **Predictors:** CSI, staffing (doctors + nurses per 1,000), beds per 1,000,
        spend per capita, and average length of stay; each predictor is standardized to mean 0
        and SD 1. The model uses 896 population-weighted country-quarter rows and
        country-clustered 95% confidence intervals ({model_a['covariance_method']}).
        A beta is the SD change in the outcome associated with a 1-SD predictor difference,
        conditional on the other listed predictors. The previously quoted staffing beta near
        -0.11 is a system-level pooled benchmark; country aggregation changes it, and the
        country-level estimate shown here is {model_a['terms'].loc[model_a['terms']['predictor'].eq('staff_per_1000'), 'beta'].iloc[0]:.3f}.
        All results are associations, not causal effects.
        """
    )

    within = models["within_country"]
    between = models["between_country"]
    st.subheader("Within-country change model")
    st.markdown(
        f"Outcome: elective-wait strain (%) with country and quarter fixed effects; spend lag = "
        f"{spend_lag} quarter(s). N={within['n']:,}, R²={within['r_squared']:.3f}; "
        f"95% intervals are {within['covariance_method']}."
    )
    st.dataframe(
        within["terms"].assign(
            predictor=lambda frame: frame["predictor"].map(term_labels).fillna(frame["predictor"])
        ),
        width="stretch",
        hide_index=True,
        column_config={
            "beta": st.column_config.NumberColumn("Standardized beta", format="%.3f"),
            "ci_low": st.column_config.NumberColumn("95% CI low", format="%.3f"),
            "ci_high": st.column_config.NumberColumn("95% CI high", format="%.3f"),
        },
    )
    st.caption(
        "A standardized beta is SD change in wait-strain per 1-SD predictor change, controlling "
        "for country and quarter effects. Spend is mostly a country-level trait, so within-country "
        "lag estimates may be imprecise."
    )
    show_measurement(
        """
        Country-quarter outcome is 100 x (weighted elective wait / that country's 2018 Q1-2020 Q1
        weighted baseline - 1). Predictors are staffing per 1,000, vacancy rate, and the selected
        contemporaneous or 1-4 quarter lag of health spend. Country and quarter indicator variables
        absorb stable country differences and common quarter shocks. Standard errors are clustered
        by country. These are within-country associations, not causal effects.
        """
    )

    st.subheader("Cross-country (between) model")
    st.markdown(
        f"Post-Pandemic country means; N={between['n']}; R²={between['r_squared']:.3f}; "
        f"95% intervals use {between['covariance_method']}."
    )
    st.dataframe(
        between["terms"].assign(
            predictor=lambda frame: frame["predictor"].map(term_labels).fillna(frame["predictor"])
        ),
        width="stretch",
        hide_index=True,
        column_config={
            "beta": st.column_config.NumberColumn("Standardized beta", format="%.3f"),
            "ci_low": st.column_config.NumberColumn("95% CI low", format="%.3f"),
            "ci_high": st.column_config.NumberColumn("95% CI high", format="%.3f"),
        },
    )
    st.caption(
        "Cross-country model: excess mortality against spend, beds, and length of stay. "
        "With 32 countries and largely fixed country traits, treat intervals and ranks cautiously. "
        "All results are associations, not causal."
    )
    show_measurement(
        """
        One observation per country: the mean of the eight Post-Pandemic country-quarter values.
        Outcome is excess deaths per 100,000. Predictors are health spend per capita, beds per
        1,000, and average length of stay; all are standardized. HC3 robust 95% intervals are
        shown. This is a descriptive between-country model (32 observations), not a causal model.
        """
    )


elif page == "Resource Proxies":
    st.header("Resource Efficiency Proxies")
    proxy_phase = st.selectbox(
        "Country phase snapshot",
        PHASES,
        index=PHASES.index("Post-Pandemic"),
        key="proxy_phase",
    )
    proxy_data = build_resource_proxies(
        filtered_phase(phase_summary, proxy_phase, filtered_country_ids)
    )
    if proxy_data.empty:
        st.info("The current country filters return no countries.")
    else:
        proxy_data["any_outlier"] = (
            proxy_data["bed_days_outlier"] | proxy_data["spend_per_bed_day_outlier"]
        )
        fig_proxy = px.scatter(
            proxy_data,
            x="bed_days_per_1000_proxy",
            y="spend_per_bed_day_proxy_usd",
            color="income_group",
            color_discrete_map=INCOME_COLORS,
            symbol="any_outlier",
            symbol_map={True: "diamond", False: "circle"},
            hover_name="country_name",
            hover_data={
                "bed_days_rank": True,
                "spend_per_bed_day_rank": True,
                "bed_days_outlier": True,
                "spend_per_bed_day_outlier": True,
            },
            labels={
                "bed_days_per_1000_proxy": "Bed-days per 1,000 proxy",
                "spend_per_bed_day_proxy_usd": "Spend per bed-day proxy (USD)",
                "income_group": "Income group",
                "any_outlier": "IQR outlier",
            },
            title=f"Country resource-intensity proxies - {proxy_phase}",
        )
        style_figure(fig_proxy, height=590)
        st.plotly_chart(
            fig_proxy,
            width="stretch",
            config=chart_config("country_resource_proxies"),
        )
        show_measurement(
            """
            **PROXIES, not observed resource use:** bed-days per 1,000 = beds per 1,000 x average
            length of stay in days. Spend per bed-day proxy = health spend per capita divided by
            (bed-days per 1,000 / 1,000). Each input is a population-weighted country-phase mean.
            Ranks are descending (rank 1 = larger proxy value). Outliers are outside 1.5 x IQR
            below Q1 or above Q3 in the currently displayed country set. There are no throughput,
            energy, water, waste, supply, or procurement measures; these proxies do not estimate
            actual utilization or environmental performance.
            """
        )
        st.dataframe(
            proxy_data[
                [
                    "country_name",
                    "income_group",
                    "bed_days_per_1000_proxy",
                    "bed_days_rank",
                    "bed_days_outlier",
                    "spend_per_bed_day_proxy_usd",
                    "spend_per_bed_day_rank",
                    "spend_per_bed_day_outlier",
                ]
            ].sort_values("bed_days_rank"),
            width="stretch",
            hide_index=True,
            column_config={
                "bed_days_per_1000_proxy": st.column_config.NumberColumn(format="%.2f"),
                "spend_per_bed_day_proxy_usd": st.column_config.NumberColumn(format="$%.2f"),
            },
        )
        st.caption(
            "Beds, length of stay, and spend are almost entirely between-country traits in this "
            "dataset; this view is a cross-country snapshot, not within-country change."
        )


elif page == "Methodology":
    st.header("Methodology and Limitations")
    st.subheader("Analysis units, dates, and weights")
    st.markdown(
        f"""
        - **Primary unit:** country (32 countries). The 212 systems are used only for a
          within-country drill-down.
        - **Country aggregation:** for every metric and quarter,
          `sum(system value x population_thousands) / sum(population_thousands)`.
        - **Baseline:** each country's own Pre-Pandemic mean, {BASELINE_START} through
          {BASELINE_END}, inclusive (2018 Q1-2020 Q1; 9 quarters).
        - **Phases:** Pre-Pandemic 2018 Q1-2020 Q1; Acute Pandemic 2020 Q2-2021 Q3;
          Recovery 2021 Q4-2022 Q4; Post-Pandemic 2023 Q1-2024 Q4.
        """
    )

    st.subheader("Capacity Strain Index")
    st.markdown(
        """
        Each country-quarter CSI is the mean of four min-max-scaled dimensions, equally weighted
        at 25%, multiplied by 100:
        1. ICU occupancy minus that country's own Pre-Pandemic mean (percentage points).
        2. Elective wait / that country's own baseline - 1 (percent).
        3. That country's own baseline ED 4-hour rate minus current rate (percentage points).
        4. Nursing/workforce vacancy rate (percent).

        Min-max scaling is performed across the 32-country x 28-quarter weighted panel. The PCA
        sensitivity version uses normalized absolute loadings of the first principal component.
        """
    )
    post_csi = phase_summary[phase_summary["pandemic_phase"].eq("Post-Pandemic")].copy()
    equal_ranks = post_csi["CSI"].rank(ascending=False)
    pca_ranks = post_csi["CSI_PCA"].rank(ascending=False)
    rank_stability = equal_ranks.corr(pca_ranks, method="spearman")
    st.write(
        f"PCA sensitivity weights: {', '.join(f'{name} {weight:.1%}' for name, weight in pca_weights.items())}. "
        f"Post-Pandemic country rank Spearman correlation vs equal weights: **{rank_stability:.2f}**."
    )

    st.subheader("Recovery thresholds and classification")
    st.markdown(
        """
        | Indicator | Back-to-baseline rule |
        |---|---|
        | ICU occupancy | Post mean <= own baseline + 2 percentage points |
        | ED within 4 hours | Post mean >= own baseline - 3 percentage points |
        | Elective wait | Post mean <= 110% of own baseline |
        | Excess mortality | Post mean <= 5 per 100k |

        Recovered = 4 indicators within threshold; Partially recovered = 1-3; Not recovered = 0.
        Return time is quarter steps after each indicator's worst Acute quarter until the first
        subsequent quarter within threshold. Averages are never used in place of the displayed
        per-country spread.
        """
    )

    st.subheader("DEA specification")
    st.markdown(
        f"""
        - **DMUs:** 32 countries, one country-phase observation; no system-level DMUs.
        - **Orientation/returns:** input-oriented; VRS (BCC) is primary, CRS is a sensitivity
          check. Scores near 1 are on the frontier; inefficient scores are below 1.
        - **Inputs:** {', '.join(DEA_INPUT_LABELS)}. Beds are an input, not an output.
        - **Outputs (higher is better):** ED 4-hour percentage, inverse elective wait
          (1 / wait weeks), and survival proxy (1000 - mortality per 1,000).
        - **Frontier options:** pooled or estimated within income group. Pooled scores mostly
          reflect income because per-capita spend spans about $23-$14,000. Within-income scores
          use different frontiers and should not be compared across groups.
        - **Peers:** DEA lambda weights identify a feasible reference mix. Spend gap is the
          observed country spend minus the lambda-weighted peer spend, divided by observed spend;
          it is not a savings forecast. Super-efficiency excludes the evaluated country to check
          frontier ranking sensitivity; infeasible cases are reported.
        """
    )

    st.subheader("Regression specification")
    st.markdown(
        """
        - Standardized OLS uses the 896 population-weighted country-quarter rows. Outcome and
          continuous predictors are standardized; 95% intervals use country-clustered covariance.
        - Within-country model: elective-wait strain against staffing, vacancy, and selected
          0-4 quarter lagged spend, with country and quarter fixed effects; intervals clustered
          by country.
        - Between-country model: Post-Pandemic country means for excess mortality, spend, beds,
          and length of stay; HC3 robust 95% intervals (32 observations).
        - One standard deviation means one standard deviation of that model's observed predictor.
          Betas are standard-deviation outcome changes per one-standard-deviation predictor
          change, conditional on the other listed terms.
        - The quoted staffing beta near -0.11 is a system-level pooled benchmark. Country
          aggregation changes that coefficient; the country-level model is used for board
          comparisons. All results are **associations, not causal effects**.
        """
    )

    st.subheader("Data dictionary")
    dictionary = pd.DataFrame(
        [
            ("CSI", "0-100 index", "Equal-weight min-max combination of ICU strain, wait strain, ED degradation, vacancy."),
            ("ICU occupancy", "%", "Population-weighted country-quarter mean; recovery judged against own baseline +2 points."),
            ("ED within 4 hours", "%", "Population-weighted country-quarter mean; recovery judged against own baseline -3 points."),
            ("Elective wait", "weeks", "Population-weighted country-quarter mean; recovery judged against 110% of own baseline."),
            ("Excess mortality", "deaths per 100k", "Population-weighted country-quarter mean; recovery judged against <=5 per 100k."),
            ("DEA efficiency", "0-1 (super-efficiency may exceed 1)", "Input-oriented country-level VRS frontier score."),
            ("Bed-days per 1,000", "bed-days proxy", "Beds per 1,000 x average length of stay in days; PROXY."),
            ("Spend per bed-day", "USD proxy", "Spend per capita / (bed-days per 1,000 / 1,000); PROXY."),
            ("Workforce", "annual survey units", "Doctors, nurses, vacancy, burnout, international recruitment; annual source rows only on Country Detail."),
        ],
        columns=["Measure", "Unit", "Definition"],
    )
    st.dataframe(dictionary, width="stretch", hide_index=True)

    st.subheader("Data-quality log")
    st.dataframe(quality_log, width="stretch", hide_index=True)
    phase_counts = raw.groupby("pandemic_phase").size().rename("system-quarter rows").reset_index()
    st.caption(
        "System-quarter rows by phase (weighted aggregation is done after these checks):"
    )
    st.dataframe(phase_counts, width="stretch", hide_index=True)
    st.markdown(
        """
        **Workforce provenance:** workforce observations are annual. In the merged quarterly
        dataset, workforce values were forward- and backward-filled by system; backward fill lets
        a later survey populate earlier quarters. The Country Detail workforce panel avoids that
        by plotting original annual survey rows only. `workforce_id` and `survey_year` are null on
        non-survey-quarter rows by design.

        **Limitations:** the dataset is fictional. It has no supply, expiry, procurement, energy,
        water, waste, or throughput (admissions/procedures) fields, so those topics cannot be
        directly assessed. There are no throughput counts; recovery uses available clinical
        proxies. Beds, length of stay, and spend are almost entirely fixed country traits and
        should not be interpreted as within-country change. Resource intensity values are
        explicitly proxies. DEA and regression estimates are relative/descriptive associations,
        not causal findings.
        """
    )


st.sidebar.divider()
st.sidebar.caption(
    f"Own baseline used throughout: {BASELINE_START} to {BASELINE_END} (2018 Q1-2020 Q1)."
)
