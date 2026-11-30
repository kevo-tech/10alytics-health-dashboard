import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from dashboard_analytics import (
    DEA_INPUTS,
    DEA_OUTPUTS,
    add_capacity_strain_index,
    build_annual_workforce,
    build_country_panel,
    build_dea_suite,
    build_phase_summary,
    build_quality_log,
    build_recovery_table,
    build_scorecard,
)


ROOT = Path(__file__).resolve().parent


class DashboardAnalyticsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.merged = pd.read_csv(ROOT / "merged_master_health_performance.csv")
        cls.workforce = pd.read_csv(ROOT / "workforce.csv")
        cls.panel = build_country_panel(cls.merged)
        cls.panel, cls.pca_weights = add_capacity_strain_index(cls.panel)
        cls.phase_summary = build_phase_summary(cls.panel)
        cls.recovery = build_recovery_table(cls.panel, cls.phase_summary)

    def test_population_weighted_country_quarter_and_baseline_window(self):
        self.assertEqual(len(self.panel), 32 * 28)
        self.assertEqual(self.panel["country_id"].nunique(), 32)
        row = self.panel.iloc[0]
        source = self.merged[
            self.merged["country_id"].eq(row["country_id"])
            & self.merged["year_quarter"].eq(row["year_quarter"])
        ]
        expected = np.average(
            source["icu_occupancy_pct"],
            weights=source["population_thousands"],
        )
        self.assertAlmostEqual(row["icu_occupancy_pct"], expected, places=10)
        baseline = self.panel[
            self.panel["quarter_start_date"].between("2018-01-01", "2020-03-31")
        ]
        self.assertTrue(
            baseline.groupby("country_id")["year_quarter"].nunique().eq(9).all()
        )

    def test_recovery_threshold_sanity_and_statuses(self):
        self.assertEqual(int(self.recovery["icu_back"].sum()), 32)
        self.assertEqual(int(self.recovery["ed_back"].sum()), 0)
        self.assertEqual(self.recovery["country_id"].nunique(), 32)
        self.assertTrue(
            self.recovery["recovery_status"].isin(
                ["Recovered", "Partially recovered", "Not recovered"]
            ).all()
        )

    def test_country_vrs_and_crs_frontiers_use_beds_as_an_input(self):
        self.assertIn("beds_per_1000", DEA_INPUTS)
        self.assertNotIn("beds_per_1000", DEA_OUTPUTS)
        post = self.phase_summary[
            self.phase_summary["pandemic_phase"].eq("Post-Pandemic")
        ]
        vrs, crs, super_vrs = build_dea_suite(post, "Pooled")
        self.assertEqual(len(vrs), 32)
        self.assertEqual(len(crs), 32)
        self.assertEqual(vrs["country_id"].nunique(), 32)
        self.assertTrue(vrs["dea_score"].between(0, 1.00001).all())
        self.assertTrue(crs["dea_score"].between(0, 1.00001).all())
        self.assertGreater(int(vrs["frontier"].sum()), 0)
        self.assertTrue(super_vrs["super_eff_feasible"].any())

    def test_within_income_frontier_benchmarks_only_same_income_group(self):
        post = self.phase_summary[
            self.phase_summary["pandemic_phase"].eq("Post-Pandemic")
        ]
        vrs, _, _ = build_dea_suite(post, "Within income group")
        self.assertEqual(len(vrs), 32)
        self.assertTrue(vrs["dea_score"].between(0, 1.00001).all())
        self.assertTrue(vrs["income_group"].eq(vrs["frontier_income_group"]).all())

    def test_scorecard_has_required_country_ranks(self):
        post = self.phase_summary[
            self.phase_summary["pandemic_phase"].eq("Post-Pandemic")
        ]
        vrs = build_dea_suite(post, "Pooled")[0]
        scorecard = build_scorecard(
            self.panel, self.phase_summary, self.recovery, vrs, "Acute Pandemic"
        )
        self.assertEqual(len(scorecard), 32)
        for column in (
            "current_strain_rank",
            "peak_strain_rank",
            "recovery_rank",
            "dea_rank",
            "selected_phase_rank",
            "segment",
        ):
            self.assertIn(column, scorecard)
        self.assertTrue(scorecard["segment"].notna().all())

    def test_annual_workforce_uses_original_survey_rows(self):
        annual = build_annual_workforce(self.workforce, self.merged, self.panel)
        self.assertEqual(annual["year"].nunique(), 7)
        self.assertEqual(annual["country_id"].nunique(), 32)
        self.assertFalse(annual[list(
            ["doctors_per_1000", "nurses_per_1000", "vacancy_rate_pct",
             "burnout_index", "international_recruit_pct"]
        )].isna().any().any())

    def test_quality_log_reports_expected_sanity_checks(self):
        quality = build_quality_log(self.merged, self.panel, self.recovery)
        statuses = dict(zip(quality["check"], quality["status"]))
        self.assertEqual(statuses["System-quarter rows"], "PASS")
        self.assertEqual(statuses["Unique countries"], "PASS")
        self.assertEqual(statuses["Unique systems"], "PASS")
        self.assertEqual(statuses["Quarter count"], "PASS")
        self.assertEqual(statuses["ICU back to baseline"], "PASS")
        self.assertEqual(statuses["ED back to baseline"], "PASS")


if __name__ == "__main__":
    unittest.main()
