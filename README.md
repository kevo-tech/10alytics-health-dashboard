# Health System Performance Dashboard

A Streamlit dashboard for exploring health-system performance and recovery metrics.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Place a prepared `merged_master_health_performance.csv` in the project root, then run:

```powershell
streamlit run app.py
```

The dataset is intentionally not included in this repository. The dashboard expects
these columns: `system_name`, `year_quarter`, `CSI`, `dea_efficiency`,
`excess_mortality_per_100k`, `health_spend_per_capita_usd`, and `vacancy_rate_pct`.
