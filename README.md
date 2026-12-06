# Spatial autocorrelation and 6-hour PM2.5 forecasting in a low-cost sensor network

Code for the study *Does Spatial Information Improve Short-Term PM2.5 Forecasts?* Data: Sensor.Community
SDS011 stations around Stuttgart, 1 Jan - 30 Nov 2026 (24 stations after quality control), with ERA5 weather.

## Pipeline

Install: `pip install -r requirements.txt`. Settings are in `config.yaml`. Run from the project folder:

| Step | Command | What it does |
|---|---|---|
| 1 | `python src/01_find_stations.py` | finds sensors near each candidate city |
| 2 | `python src/01b_probe_availability.py` | checks archive availability and selects spatially spread stations |
| 3 | `python src/02_download_pm25.py` | downloads daily files, averages to hourly PM2.5 |
| 4 | `python src/03_download_weather.py` | downloads ERA5-Land / ERA5 weather (Open-Meteo) |
| 5 | `python src/04_build_dataset.py` | quality control and merged dataset |
| 6 | `python src/05_spatial_analysis.py` | Moran's I (RQ1) |
| 7 | `python src/06_forecast_eval.py` | spatial vs non-spatial XGBoost, forward-chaining (RQ2) |
| 8 | `python src/07_spatial_cv.py` | spatial block cross-validation (RQ3) |

Diagnostics: `05b_check_correlation.py` (pair correlation vs distance), `05c_check_stations.py` (per-station summary).
Results are written to `reports/`.

## Data and attribution

- PM2.5: [Sensor.Community](https://archive.sensor.community) open archive.
- Weather: [Open-Meteo](https://open-meteo.com) (ERA5 / ERA5-Land, CC BY 4.0, non-commercial use). Please attribute.
- Raw data are not included; the scripts download them. `data/interim/stations_selected_stuttgart.csv` lists the selected stations.

## License

Code: MIT (see `LICENSE`).