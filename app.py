"""F1 2026 Championship Prediction - f1ml-inspired Streamlit Frontend."""

from __future__ import annotations

import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"

import pickle
import time

import numpy as np
import pandas as pd
import sklearn
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(page_title="F1 2026 Championship Prediction with ML", layout="centered")

F1_2026_GRID = [
    ("Max Verstappen", "Red Bull Racing Honda RBPT"),
    ("Lando Norris", "McLaren Mercedes"),
    ("Charles Leclerc", "Ferrari"),
    ("Lewis Hamilton", "Ferrari"),
    ("Oscar Piastri", "McLaren Mercedes"),
    ("George Russell", "Mercedes"),
    ("Fernando Alonso", "Aston Martin Aramco Mercedes"),
    ("Carlos Sainz", "Williams Mercedes"),
]


@st.cache_data
def load_data() -> pd.DataFrame:
    return pd.read_csv("cleaned_f1.csv")


@st.cache_resource
def load_bundle() -> dict:
    df = load_data()
    try:
        with open("f1_model.pkl", "rb") as f:
            b = pickle.load(f)
        if b.get("sklearn_version") == sklearn.__version__:
            return b
    except Exception:
        pass
    feature_cols = ["Track", "Driver", "Team", "Set Fastest Lap", "Starting Grid", "Laps", "Season", "driver_avg_pts", "team_avg_pts"]
    X, y = df[feature_cols].copy(), df["Podium"].astype(int)
    Xtrain, Xtest, ytrain, ytest = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    num_cols = X.select_dtypes(include=["int64", "float64", "int32"]).columns.tolist()
    cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    pre = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), num_cols),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("encoder", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
    ])
    pipe = Pipeline([("preprocessor", pre), ("classifier", RandomForestClassifier(n_estimators=150, random_state=42))])
    pipe.fit(Xtrain, ytrain)
    return {"model": pipe, "best_model_name": "RandomForestClassifier", "metrics": [], "features": feature_cols, "sklearn_version": sklearn.__version__}


df = load_data()
bundle = load_bundle()

st.sidebar.title("Model Input")
season = st.sidebar.selectbox("Season", [2026, 2025, 2024], index=0)
rounds = st.sidebar.number_input("Total Grands Prix to Simulate", min_value=5, max_value=24, value=24, step=1)
randomness = st.sidebar.slider("Randomness factor", min_value=0, max_value=100, value=15, step=1)
model_choice = st.sidebar.selectbox("Model selection", [bundle["best_model_name"], "Multi-Modal Pipeline"])
predict_btn = st.sidebar.button("Predict")
st.sidebar.markdown("Inspired by [f1ml](https://github.com/Jared-Chan/f1ml).")

st.title("F1 2026 Championship Prediction with Machine Learning")
st.markdown("***")

if predict_btn:
    probar = st.progress(0)
    rng = np.random.default_rng(2026 + randomness)
    tracks = df["Track"].dropna().unique().tolist()
    drv_pts = df.groupby("Driver")["Points"].mean().to_dict()
    team_pts = df.groupby("Team")["Points"].mean().to_dict()
    pts_table = [25, 18, 15, 12, 10, 8, 6, 4]

    standings = {d: 0 for d, _ in F1_2026_GRID}
    trajectory = {d: [] for d, _ in F1_2026_GRID}

    for rnd in range(1, int(rounds) + 1):
        track = tracks[(rnd - 1) % len(tracks)]
        race_scores = []
        for idx, (drv, tm) in enumerate(F1_2026_GRID):
            grid = int(max(1, min(20, idx + 1 + rng.integers(-2, 3))))
            row = pd.DataFrame([{
                "Track": track,
                "Driver": drv,
                "Team": tm,
                "Set Fastest Lap": "Yes" if grid <= 3 else "No",
                "Starting Grid": grid,
                "Laps": 57,
                "Season": season,
                "driver_avg_pts": drv_pts.get(drv, 8.0),
                "team_avg_pts": team_pts.get(tm, 8.0),
            }])
            p_pod = float(bundle["model"].predict_proba(row)[0][1])
            score = p_pod + (rng.random() - 0.5) * (randomness / 100.0)
            race_scores.append((drv, score))

        race_scores.sort(key=lambda x: x[1], reverse=True)
        for pos_idx, (drv, _) in enumerate(race_scores):
            standings[drv] += pts_table[pos_idx]
        for drv, _ in F1_2026_GRID:
            trajectory[drv].append(standings[drv])

        probar.progress(rnd / int(rounds))
        time.sleep(0.02)

    traj_df = pd.DataFrame(trajectory, index=[f"GP {r}" for r in range(1, int(rounds) + 1)])
    champ_df = pd.DataFrame([{"Driver": d, "Team": t, "Points": standings[d]} for d, t in F1_2026_GRID]).sort_values("Points", ascending=False).reset_index(drop=True)
    champion = champ_df.loc[0, "Driver"]

    st.success(f"Projected {season} World Champion: {champion} ({champ_df.loc[0, 'Points']} pts)")
    st.subheader("Championship Points Progression")
    st.line_chart(traj_df)
    st.subheader("Final Drivers' Standings")
    st.dataframe(champ_df, use_container_width=True, hide_index=True)
else:
    st.info("Configure Season, Grands Prix, and Randomness in the sidebar and click Predict.")
    if bundle.get("metrics"):
        st.subheader("Trained Pipeline Benchmark (2023-2024 Real F1 Race Results)")
        st.dataframe(pd.DataFrame(bundle["metrics"]), use_container_width=True, hide_index=True)
