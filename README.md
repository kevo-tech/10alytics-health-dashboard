# Healthcare Operations Performance & Recovery Review

A Streamlit dashboard for board-level comparison of fictional healthcare performance data.
It is a descriptive decision-support tool, not a forecast or causal evaluation.

## Run locally

```powershell
python -m pip install -r requirements.txt
streamlit run app.py
```

Run the analytics checks with:

```powershell
python -m unittest test_dashboard_analytics
```

## Pages

1. **Country Scorecard** - sortable, filterable country table for Post-Pandemic CSI, Acute peak
   strain, recovery status, VRS efficiency, ranks, and strain-efficiency segment. Selecting a
   country row opens its detail page.
2. **Recovery View** - compares each country's own Pre-Pandemic baseline, Acute mean, and
   Post-Pandemic mean for ICU occupancy, ED 4-hour performance, elective waiting time, and excess
   mortality. Includes explicit thresholds, country-level spread, and quarters to return.
3. **Strain vs Efficiency** - retains country CSI and DEA trend charts, adds a four-quadrant
   country scatter, and keeps the strain-vs-excess-mortality bubble chart at country-phase level.
4. **DEA Efficiency** - country-level input-oriented VRS results, CRS sensitivity, pooled or
   within-income-group frontiers, peers, spend gaps, and super-efficiency rank robustness.
5. **Country Detail** - 28-quarter clinical trends against the country's own baseline, DEA trend,
   original annual workforce survey values, and a regional-system strain table for drill-down.
6. **Driver Analysis** - standardized excess-mortality OLS with confidence intervals, a
   country/quarter fixed-effects waiting-strain model, and a cross-country model; spend lag is
   selectable from 0 to 4 quarters.
7. **Resource Proxies** - country rankings and outlier flags for bed-days per 1,000 and spend per
   bed-day. Both are explicitly labelled proxies.
8. **Methodology** - formulas, model specifications, data dictionary, quality checks, and
   limitations.

Every chart includes a **How is this measured?** expander. Plotly charts offer 300-DPI PNG export.
The white page theme and dark dropdown list are configured in `.streamlit/config.toml` and `app.py`.

## Core measures

- **Country aggregation:** system measures are weighted within each quarter by
  `health_system.population_thousands`. The 212 systems are used only for within-country detail;
  the primary analysis has 32 countries.
- **Baseline:** each country's own Pre-Pandemic mean from 2018 Q1 through 2020 Q1 inclusive
  (9 quarters). Phase windows are Pre-Pandemic 2018 Q1-2020 Q1, Acute 2020 Q2-2021 Q3,
  Recovery 2021 Q4-2022 Q4, and Post-Pandemic 2023 Q1-2024 Q4.
- **CSI:** four min-max-scaled dimensions with equal 25% weights: ICU occupancy above own
  baseline, elective wait relative to own baseline, ED degradation from own baseline, and staff
  vacancy. The index ranges from 0 to 100; PCA weights are shown as a sensitivity check.
- **Recovery thresholds:** ICU <= baseline +2 percentage points; ED >= baseline -3 points;
  elective wait <=110% of baseline; excess mortality <=5 per 100k. Recovered means 4 of 4
  indicators meet threshold, partially recovered means 1-3, and not recovered means 0.
- **DEA:** 32 country DMUs. Inputs are health spend per capita, beds per 1,000, and combined
  doctors plus nurses per 1,000. Outputs are ED 4-hour rate, inverse elective wait, and a survival proxy
  (1000 - mortality per 1,000). Input-oriented VRS is primary; CRS and super-efficiency are
  sensitivity checks. Pooled scores mostly reflect income differences; the within-income option
  uses separate frontiers.
- **Resource proxies:** bed-days per 1,000 = beds per 1,000 x average length of stay. Spend per
  bed-day = spend per capita / (bed-days per 1,000 / 1,000). These are not observed throughput or
  consumption.
- **Regressions:** standardized betas express SD outcome change per 1-SD predictor change.
  Models include country-clustered or HC3 robust 95% intervals as documented on the page.
  Results are associations, not causal effects.

## Data and limitations

The supplied dataset is fictional and contains 5,936 system-quarter observations, 212 systems,
32 countries, 28 quarters, and annual workforce survey data. In the merged quarterly file,
workforce measures were forward- and backward-filled by system; backward fill allows later survey
values to populate earlier quarters. The Country Detail workforce panel instead uses the original
annual survey rows.

There are no direct supply, expiry, procurement, energy, water, waste, or throughput
(admissions/procedures) fields. These topics cannot be assessed directly. Recovery uses available
clinical proxies because throughput counts are absent. Beds, length of stay, and spend are almost
entirely between-country traits and should not be interpreted as within-country changes.
