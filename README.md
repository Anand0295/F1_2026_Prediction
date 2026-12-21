# F1 2026 Championship Prediction

## About Dataset

This project uses real Formula 1 race results from the 2023 and 2024 seasons (`data/f1_2023_results.csv` and `data/f1_2024_results.csv`, 919 driver-race records).

Inside `EDA.ipynb`, a multi-modal `ColumnTransformer` + `Pipeline` fuses circuit, driver, constructor, starting grid, and rolling driver/team points averages to predict podium finishes (`RandomForestClassifier` at 91.67% accuracy). The Streamlit UI (`app.py`) simulates a 24-race 2026 championship in an `f1ml`-inspired layout.

## Dataset Features

- **Track / Driver / Team:** Grand Prix circuit, driver name, and constructor.
- **Starting Grid / Laps / Set Fastest Lap:** Qualifying position, race distance, and fastest-lap indicator.
- **driver_avg_pts / team_avg_pts:** Historical driver and constructor points averages.
- **Podium:** Binary target (`1` = Top-3 finish, `0` = P4 or lower).

## Potential Applications

- Drivers' Championship points progression simulation across a 24-race calendar.
- Podium probability modeling from qualifying grid and constructor form.

## Learning Objectives

- Combine categorical race entities and numerical telemetry inside `ColumnTransformer`.
- Build an interactive `f1ml`-inspired Streamlit championship simulator.

## Dataset Characteristics

- **Rows:** 919 real F1 race results (`cleaned_f1.csv`)
- **Format:** CSV
- **Domain:** Motorsport Telemetry and Championship Forecasting

This project is structured for reproducible exploration and clean deployment on Streamlit Community Cloud.

## Live App

- Live Demo: https://f12026prediction-hyzwbtgaxn2ycggc6wapp9u.streamlit.app/
