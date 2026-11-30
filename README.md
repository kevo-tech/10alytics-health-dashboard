# Health System Performance Dashboard

A Streamlit dashboard for exploring health-system performance and recovery metrics.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Run locally

```powershell
streamlit run app.py
```

## Data

The repository includes the source CSVs and the generated `merged_master_health_performance.csv` used by the dashboard. The app reads the merged file from the repository root. These datasets are publicly accessible because this repository is public.

## Deploy

On Streamlit Community Cloud, select this repository, the `main` branch, and `app.py` as the app entry point.
