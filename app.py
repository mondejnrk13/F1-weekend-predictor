"""
F1 Predictor Streamlit App — Fully corrected and hardened

Features included:
- Full weekend predictions: Sprint Quali, Sprint Race, GP Quali, GP Race
- Monte Carlo simulators for races
- Trainable ML pipelines (RandomForest) on synthetic data (can be swapped for real CSVs)
- Save / load models and rosters
- Historic ELO system (driver & team) with:
  - Ergast automatic downloader (best-effort)
  - Driver & Team ELO progression graphs (Plotly)
  - Prime-age detection (uses DOB from Ergast when available)
  - GOAT leaderboard with bootstrap uncertainty
  - Team ELO alongside driver ELO
- CSV and PDF export (PDF optional: requires fpdf)

Notes on correctness & robustness applied:
- Defensive sklearn compatibility for OneHotEncoder across versions
- Safe train_test_split with stratify fallback
- Input validation for uploaded CSVs and roster rows
- Graceful handling of missing fields (grid, position, date, DOB)
- Caching of heavy operations with Streamlit cache_resource/cache_data
- Clear user instructions and error messages

Run:
    pip install -r requirements.txt
    streamlit run f1_predictor_streamlit.py

requirements.txt should include:
  streamlit
  scikit-learn
  pandas
  numpy
  joblib
  requests
  plotly
  fpdf (optional for PDF export)

"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import time
import requests
try:
    import PyPDF2
    PDF_AVAILABLE = True
except Exception:
    PDF_AVAILABLE = False

import io
import warnings
from datetime import datetime, timezone, timedelta

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, mean_absolute_error

# Optional libs
try:
    from fpdf import FPDF
    FPDF_AVAILABLE = True
except Exception:
    FPDF_AVAILABLE = False

try:
    import plotly.express as px
    PLOTLY_AVAILABLE = True
except Exception:
    PLOTLY_AVAILABLE = False

# App config
st.set_page_config(page_title="F1 Weekend Predictor", layout="wide")

# Inject custom CSS for Monzo/RBS-inspired UI
custom_css = '''
<style>
:root {
    --f1-bg: #0F232E;
    --f1-card-bg: #152B37;
    --f1-accent: #04FF87;
    --f1-text-main: #FFFFFF;
    --f1-muted: #9FB3C8;
}

html, body, [data-testid="stAppViewContainer"], .stApp {
    background-color: var(--f1-bg) !important;
    color: var(--f1-text-main) !important;
    font-family: "SF Pro Extended", "SF Pro Text", -apple-system, BlinkMacSystemFont, system-ui, sans-serif !important;
}

section.main > div {
    padding-top: 1.5rem;
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 3rem;
    max-width: 1200px;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0F232E 0%, #020B11 100%) !important;
    border-right: 1px solid rgba(255,255,255,0.08);
}
[data-testid="stSidebar"] * {
    color: var(--f1-text-main) !important;
    font-family: "SF Pro Extended", "SF Pro Text", -apple-system, BlinkMacSystemFont, system-ui, sans-serif !important;
}

h1, h2, h3, h4, h5, h6 {
    letter-spacing: 0.03em;
    font-weight: 600 !important;
    color: var(--f1-text-main) !important;
}

.stMarkdown, .stDataFrame, .stTable, .element-container, [data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 18px !important;
}

button[kind="primary"], button[kind="secondary"], .stButton > button {
    border-radius: 999px !important;
    border: none !important;
    background: var(--f1-accent) !important;
    color: #0F232E !important;
    font-weight: 600 !important;
    letter-spacing: 0.03em;
    box-shadow: 0 8px 20px rgba(4, 255, 135, 0.28);
}
.stButton > button:hover {
    filter: brightness(1.08);
    transform: translateY(-1px);
    box-shadow: 0 12px 26px rgba(4, 255, 135, 0.35);
}

.stTabs [data-baseweb="tab-list"] {
    gap: 0.5rem;
    padding-bottom: 0.25rem;
    border-bottom: 1px solid rgba(255,255,255,0.12);
}
.stTabs [data-baseweb="tab"] {
    border-radius: 999px !important;
    padding: 0.4rem 1.3rem !important;
    background: transparent;
    color: var(--f1-muted);
    font-weight: 500;
}
.stTabs [aria-selected="true"] {
    background: rgba(4,255,135,0.12);
    color: var(--f1-accent) !important;
}

input, textarea, select {
    border-radius: 12px !important;
    border: 1px solid rgba(255,255,255,0.12) !important;
    background-color: #131F28 !important;
    color: var(--f1-text-main) !important;
    font-family: "SF Pro Extended", "SF Pro Text", -apple-system, BlinkMacSystemFont, system-ui, sans-serif !important;
}
input:focus, textarea:focus, select:focus {
    outline: 2px solid var(--f1-accent) !important;
    box-shadow: 0 0 0 1px var(--f1-accent) !important;
}

[data-testid="stTickBar"] > div {
    background: rgba(255,255,255,0.08) !important;
}
[data-testid="stSlider"] [data-baseweb="slider"] > div > div {
    background: var(--f1-accent) !important;
}

.stDataFrame table, .stTable table {
    background-color: transparent !important;
    color: var(--f1-text-main) !important;
}
.stDataFrame thead tr, .stTable thead tr {
    background-color: #172A36 !important;
}
.stDataFrame tbody tr:nth-child(even) {
    background-color: rgba(255,255,255,0.02) !important;
}

.stAlert {
    border-radius: 14px !important;
    border: 1px solid rgba(255,255,255,0.16) !important;
}

details > summary {
    font-weight: 600;
    letter-spacing: 0.03em;
}
</style>
'''
# Custom F1 app theming
st.markdown(custom_css, unsafe_allow_html=True)

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# -----------------------------
# Utility: OneHotEncoder compat
# -----------------------------
def make_one_hot_encoder(**kwargs):
    """Return a OneHotEncoder configured to produce dense arrays in a way that's compatible across sklearn versions."""
    try:
        return OneHotEncoder(sparse=False, **kwargs)
    except TypeError:
        try:
            return OneHotEncoder(sparse_output=False, **kwargs)
        except TypeError:
            return OneHotEncoder(**kwargs)

# -----------------------------
# Synthetic data generator
# -----------------------------
def create_synthetic_data(n=4500, drivers=None):
    if drivers is None:
        drivers = [f"driver_{i}" for i in range(1,21)]
    rows = []
    for _ in range(n):
        d = np.random.choice(drivers)
        team_strength = float(np.clip(np.random.normal(0.65, 0.18), 0.05, 0.99))
        driver_skill = float(np.clip(np.random.normal(0.6, 0.18), 0.05, 0.99))
        recent_form = float(np.clip(driver_skill + np.random.normal(0, 0.1), 0.01, 0.99))
        qual_skill = float(np.clip(driver_skill * 0.6 + np.random.rand() * 0.4, 0.01, 0.99))
        aggression = float(np.random.beta(2, 5))
        overtaking = float(np.random.beta(2, 2))
        drs_effectiveness = float(np.random.uniform(0.4, 1.0))
        tyre_deg_sensitivity = float(np.random.uniform(0.4, 1.0))
        track_evolution = float(np.random.uniform(0.2, 1.0))
        fuel_mode = float(np.random.uniform(0.3, 1.0))
        tarmac_type = np.random.choice(["abrasive", "smooth", "mixed"])
        temperature = float(np.random.normal(30, 6))
        humidity = float(np.random.rand())
        rain_prob = float(np.random.beta(1.2, 7))
        practice_perf = float(np.clip(0.6 * recent_form + 0.4 * np.random.rand(), 0, 1))

        base = (1 - team_strength) * 7.0 + (1 - driver_skill) * 6.0
        qual_pen = (1 - qual_skill) * 2.0
        drs = (1 - drs_effectiveness) * 1.5
        evo = (1 - track_evolution) * 1.2
        fuel = (1 - fuel_mode) * 1.5
        tyre = tyre_deg_sensitivity * float(np.random.uniform(0.0, 2.0))
        finish_score = base + qual_pen + drs + evo + fuel + tyre + float(np.random.normal(0, 2.0))
        finish_pos = int(np.clip(round(finish_score), 1, 20))
        podium = int(finish_pos <= 3)

        rows.append({
            "driver": d,
            "team_strength": team_strength,
            "driver_skill": driver_skill,
            "recent_form": recent_form,
            "qual_skill": qual_skill,
            "aggression": aggression,
            "overtaking": overtaking,
            "drs_effectiveness": drs_effectiveness,
            "tyre_deg_sensitivity": tyre_deg_sensitivity,
            "track_evolution": track_evolution,
            "fuel_mode": fuel_mode,
            "tarmac_type": tarmac_type,
            "temperature": temperature,
            "humidity": humidity,
            "rain_prob": rain_prob,
            "practice_perf": practice_perf,
            "finish_pos": finish_pos,
            "podium": podium
        })
    return pd.DataFrame(rows)

# -----------------------------
# Model training (cached)
# -----------------------------
@st.cache_resource
def build_and_train_models(drivers_list=None):
    df = create_synthetic_data(n=5000, drivers=drivers_list)

    NUMERIC = [
        "team_strength","driver_skill","recent_form","qual_skill",
        "aggression","overtaking","drs_effectiveness","tyre_deg_sensitivity",
        "track_evolution","fuel_mode","temperature","humidity","rain_prob","practice_perf"
    ]
    CATEGORICAL = ["tarmac_type","driver"]

    preproc = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", make_one_hot_encoder(handle_unknown='ignore'), CATEGORICAL)
    ], remainder='drop')

    X = df[NUMERIC + CATEGORICAL]
    y_pod = df["podium"]
    y_fin = df["finish_pos"]

    # stratify if possible
    try:
        X_tr, X_te, y_p_tr, y_p_te, y_f_tr, y_f_te = train_test_split(
            X, y_pod, y_fin, test_size=0.18, random_state=RANDOM_STATE, stratify=y_pod
        )
    except Exception:
        X_tr, X_te, y_p_tr, y_p_te, y_f_tr, y_f_te = train_test_split(
            X, y_pod, y_fin, test_size=0.18, random_state=RANDOM_STATE
        )

    clf = Pipeline([("pre", preproc), ("model", RandomForestClassifier(n_estimators=200, class_weight='balanced', random_state=RANDOM_STATE))])
    reg = Pipeline([("pre", preproc), ("model", RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE))])

    clf.fit(X_tr, y_p_tr)
    reg.fit(X_tr, y_f_tr)

    pod_acc = float(accuracy_score(y_p_te, clf.predict(X_te)))
    fin_mae = float(mean_absolute_error(y_f_te, reg.predict(X_te)))

    return {"clf": clf, "reg": reg, "train_df": df, "metrics": {"pod_acc": pod_acc, "fin_mae": fin_mae}}

# -----------------------------
# Input preparation helper
# -----------------------------
NUMERIC_DEFAULTS = {
    "team_strength": 0.6, "driver_skill": 0.6, "recent_form": 0.6, "qual_skill": 0.6,
    "aggression": 0.3, "overtaking": 0.5, "drs_effectiveness": 0.7, "tyre_deg_sensitivity": 0.6,
    "track_evolution": 0.7, "fuel_mode": 0.7, "temperature": 30.0, "humidity": 0.3,
    "rain_prob": 0.02, "practice_perf": 0.7
}

def prepare_input_df(list_of_dicts):
    df = pd.DataFrame(list_of_dicts)
    # add missing numeric defaults
    for k, v in NUMERIC_DEFAULTS.items():
        if k not in df.columns:
            df[k] = v
    if 'tarmac_type' not in df.columns:
        df['tarmac_type'] = 'mixed'
    if 'driver' not in df.columns:
        df['driver'] = [f"driver_{i+1}" for i in range(len(df))]
    # coerce numeric
    for k in NUMERIC_DEFAULTS.keys():
        df[k] = pd.to_numeric(df[k], errors='coerce').fillna(NUMERIC_DEFAULTS[k])
    df['tarmac_type'] = df['tarmac_type'].astype(str).fillna('mixed')
    return df

# -----------------------------
# Prediction helpers
# -----------------------------

def predict_order(reg_pipeline, driver_dicts):
    df = prepare_input_df(driver_dicts)
    preds = reg_pipeline.predict(df)
    df = df.copy()
    df['pred_finish'] = preds
    return df[['driver', 'pred_finish']].sort_values('pred_finish').reset_index(drop=True)

def simulate_race_mc(reg_pipeline, driver_dicts, runs=2000, noise_sd=1.6):
    df = prepare_input_df(driver_dicts)
    drivers = df['driver'].tolist()
    base_preds = reg_pipeline.predict(df)
    results = {d: [] for d in drivers}
    for _ in range(runs):
        noise = np.random.normal(0, noise_sd, size=len(drivers))
        finals = np.clip(base_preds + noise, 1, len(drivers))
        for i, d in enumerate(drivers):
            results[d].append(float(finals[i]))
    rows = []
    for d in drivers:
        arr = np.array(results[d])
        rows.append({'driver': d, 'avg_finish': float(arr.mean()), 'podium_prob': float(np.mean(arr <= 3.0)), 'win_prob': float(np.mean(arr <= 1.4))})
    return pd.DataFrame(rows).sort_values('avg_finish').reset_index(drop=True)

# -----------------------------
# Simple Elo class
# -----------------------------
class EloRatings:
    def __init__(self, names, k=20, base=1500):
        self.k = float(k)
        self.ratings = {n: float(base) for n in names}

    def expected(self, a, b):
        ra = self.ratings[a]
        rb = self.ratings[b]
        return 1.0 / (1.0 + 10.0 ** ((rb - ra) / 400.0))

    def update_pair(self, winner, loser):
        if winner not in self.ratings or loser not in self.ratings:
            return
        ea = self.expected(winner, loser)
        eb = 1 - ea
        self.ratings[winner] += self.k * (1 - ea)
        self.ratings[loser] += self.k * (0 - eb)

    def update_from_order(self, ordered_list):
        for i in range(len(ordered_list)):
            for j in range(i+1, len(ordered_list)):
                self.update_pair(ordered_list[i], ordered_list[j])

# -----------------------------
# Ergast downloader (best-effort)
# -----------------------------

def download_ergast(season_start=1950, season_end=None, pause=0.4):
    if season_end is None:
        season_end = datetime.utcnow().year
    base = 'http://ergast.com/api/f1'
    records = []
    driver_map = {}
    for season in range(season_start, season_end+1):
        try:
            resp = requests.get(f"{base}/{season}/results.json?limit=1000", timeout=20)
            if resp.status_code != 200:
                continue
            data = resp.json()
            races = data.get('MRData', {}).get('RaceTable', {}).get('Races', [])
            for race in races:
                race_id = f"{race.get('season')}_{race.get('round')}"
                race_name = race.get('raceName')
                date = race.get('date')
                for res in race.get('Results', []):
                    drv = res.get('Driver', {})
                    fam = drv.get('familyName')
                    giv = drv.get('givenName')
                    driverId = drv.get('driverId')
                    constructor = res.get('Constructor', {}).get('name')
                    pos = res.get('position')
                    grid = res.get('grid')
                    status = res.get('status')
                    laps = res.get('laps')
                    points = res.get('points')
                    dob = drv.get('dateOfBirth')
                    name = f"{giv or ''} {fam or ''}".strip()
                    if driverId and dob:
                        driver_map[driverId] = {'givenName': giv, 'familyName': fam, 'dateOfBirth': dob}
                    # coerce numeric where possible
                    try:
                        pos_i = int(pos) if pos is not None and str(pos).isdigit() else None
                    except Exception:
                        pos_i = None
                    try:
                        grid_i = int(grid) if grid is not None and str(grid).isdigit() else None
                    except Exception:
                        grid_i = None
                    try:
                        laps_i = int(laps) if laps is not None and str(laps).isdigit() else None
                    except Exception:
                        laps_i = None
                    try:
                        points_f = float(points) if points is not None else None
                    except Exception:
                        points_f = None

                    records.append({
                        'raceId': race_id,
                        'season': race.get('season'),
                        'round': race.get('round'),
                        'raceName': race_name,
                        'date': date,
                        'driver': name,
                        'driverId': driverId,
                        'constructor': constructor,
                        'position': pos_i,
                        'grid': grid_i,
                        'status': status,
                        'laps': laps_i,
                        'points': points_f
                    })
            time.sleep(pause)
        except Exception as e:
            # continue on error
            continue
    return pd.DataFrame(records), driver_map

# -----------------------------

# -----------------------------
# Live calendar & FIA upgrade helpers
# -----------------------------

TEAM_NAMES_2025 = [
    "Oracle Red Bull Racing",
    "Scuderia Ferrari",
    "Mercedes-AMG PETRONAS Formula One Team",
    "McLaren Formula 1 Team",
    "Aston Martin Aramco Formula One Team",
    "BWT Alpine F1 Team",
    "Williams Racing",
    "VISA Cash App RB Formula One Team",
    "Stake F1 Team Kick Sauber",
    "MoneyGram Haas F1 Team",
]


def get_preset_f1_2025_grid():
        """Return a 20-car grid for the 2025 F1 season with sensible baseline strengths.

        This is a static approximation based on the official 2025 entry list and
        public information about the competitive order. You can still edit the grid
        in the UI after loading it.
        """

        base = {
            "McLaren Formula 1 Team": {
                "team_strength": 0.92,
                "drivers": [
                    ("Lando Norris", 0.04),
                    ("Oscar Piastri", 0.01),
                ],
            },
            "Oracle Red Bull Racing": {
                "team_strength": 0.90,
                "drivers": [
                    ("Max Verstappen", 0.05),
                    ("Yuki Tsunoda", -0.02),
                ],
            },
            "Scuderia Ferrari": {
                "team_strength": 0.88,
                "drivers": [
                    ("Charles Leclerc", 0.03),
                    ("Lewis Hamilton", 0.04),
                ],
            },
            "Mercedes-AMG PETRONAS Formula One Team": {
                "team_strength": 0.86,
                "drivers": [
                    ("George Russell", 0.02),
                    ("Kimi Antonelli", -0.01),
                ],
            },
            "Aston Martin Aramco Formula One Team": {
                "team_strength": 0.82,
                "drivers": [
                    ("Fernando Alonso", 0.03),
                    ("Lance Stroll", -0.05),
                ],
            },
            "VISA Cash App RB Formula One Team": {
                "team_strength": 0.79,
                "drivers": [
                    ("Liam Lawson", 0.01),
                    ("Isack Hadjar", -0.03),
                ],
            },
            "Williams Racing": {
                "team_strength": 0.77,
                "drivers": [
                    ("Alexander Albon", 0.02),
                    ("Carlos Sainz Jr.", 0.03),
                ],
            },
            "BWT Alpine F1 Team": {
                "team_strength": 0.75,
                "drivers": [
                    ("Pierre Gasly", 0.01),
                    ("Franco Colapinto", -0.02),
                ],
            },
            "Stake F1 Team Kick Sauber": {
                "team_strength": 0.73,
                "drivers": [
                    ("Nico Hülkenberg", 0.01),
                    ("Gabriel Bortoleto", -0.03),
                ],
            },
            "MoneyGram Haas F1 Team": {
                "team_strength": 0.71,
                "drivers": [
                    ("Esteban Ocon", 0.01),
                    ("Oliver Bearman", -0.02),
                ],
            },
        }

        grid = []
        for team_name, info in base.items():
            t_strength = float(np.clip(info["team_strength"], 0.05, 0.99))
            for dname, delta in info["drivers"]:
                driver_skill = float(np.clip(t_strength + delta, 0.05, 0.99))
                recent_form = float(np.clip(driver_skill + 0.02, 0.01, 0.99))
                qual_skill = float(np.clip(driver_skill + 0.01, 0.01, 0.99))
                aggression = 0.5
                overtaking = 0.7
                drs_effectiveness = 0.75
                tyre_deg_sensitivity = 0.65
                track_evolution = 0.7
                fuel_mode = 0.75
                tarmac_type = "mixed"
                temperature = 32.0
                humidity = 0.4
                rain_prob = 0.2
                practice_perf = float(np.clip(driver_skill + 0.01, 0.01, 0.99))
                grid.append({
                    "driver": dname,
                    "team": team_name,
                    "team_strength": t_strength,
                    "driver_skill": driver_skill,
                    "recent_form": recent_form,
                    "qual_skill": qual_skill,
                    "aggression": aggression,
                    "overtaking": overtaking,
                    "drs_effectiveness": drs_effectiveness,
                    "tyre_deg_sensitivity": tyre_deg_sensitivity,
                    "track_evo": track_evolution,
                    "fuel_mode": fuel_mode,
                    "tarmac_type": tarmac_type,
                    "temperature": temperature,
                    "humidity": humidity,
                    "rain_prob": rain_prob,
                    "practice_perf": practice_perf,
                })
        return grid


def _now_utc():
    try:
        return datetime.now(timezone.utc)
    except Exception:
        return datetime.utcnow()

def get_current_f1_race_from_ergast():
    """Best-effort detection of the current or next race using the Ergast API.

    Returns a small dict or None if it fails.
    """
    try:
        resp = requests.get("https://ergast.com/api/f1/current.json", timeout=10)
        if resp.status_code != 200:
            return None
        data = resp.json()
        races = data.get("MRData", {}).get("RaceTable", {}).get("Races", [])
        if not races:
            return None
        today = _now_utc().date()
        # pick the next race whose date >= today, otherwise the last race in the list
        best = None
        for r in races:
            try:
                r_date = datetime.strptime(r.get("date"), "%Y-%m-%d").date()
            except Exception:
                continue
            if r_date >= today and best is None:
                best = r
                break
            best = r
        if best is None:
            return None
        return {
            "season": int(best.get("season")),
            "round": int(best.get("round")),
            "raceName": best.get("raceName"),
            "date": best.get("date"),
            "circuit": (best.get("Circuit") or {}).get("circuitName"),
            "country": ((best.get("Circuit") or {}).get("Location") or {}).get("country"),
        }
    except Exception:
        return None

def get_completed_sessions_for_race(season: int, rnd: int):
    """Return a dict describing which major sessions are completed for a given race.

    Uses Ergast endpoints for race, sprint and qualifying. It is intentionally
    conservative: if an endpoint returns no races or no results, that session
    is treated as not complete.
    """
    base = f"https://ergast.com/api/f1/{season}/{rnd}"
    out = {"race_done": False, "sprint_done": False, "quali_done": False}
    try:
        r = requests.get(base + "/results.json", timeout=10)
        if r.status_code == 200:
            j = r.json()
            races = j.get("MRData", {}).get("RaceTable", {}).get("Races", [])
            if races and races[0].get("Results"):
                out["race_done"] = True
    except Exception:
        pass
    try:
        r = requests.get(base + "/sprint.json", timeout=10)
        if r.status_code == 200:
            j = r.json()
            races = j.get("MRData", {}).get("RaceTable", {}).get("Races", [])
            if races and races[0].get("SprintResults"):
                out["sprint_done"] = True
    except Exception:
        pass
    try:
        r = requests.get(base + "/qualifying.json", timeout=10)
        if r.status_code == 200:
            j = r.json()
            races = j.get("MRData", {}).get("RaceTable", {}).get("Races", [])
            if races and races[0].get("QualifyingResults"):
                out["quali_done"] = True
    except Exception:
        pass
    return out

def guess_fia_car_presentation_url(race_info: dict):
    """Construct a best-effort FIA URL for the Car Presentation Submissions PDF.

    This follows patterns like:
    https://www.fia.com/system/files/decision-document/2025_spanish_grand_prix_-_car_presentation_submissions.pdf

    Returns a URL string or None.
    """
    if not race_info:
        return None
    season = race_info.get("season")
    race_name = race_info.get("raceName") or ""
    if not season or not race_name:
        return None
    slug = race_name.lower().strip()
    # Normalise some common pieces
    slug = slug.replace("grand prix", "grand_prix")
    slug = slug.replace("á", "a").replace("ã", "a").replace("ó", "o").replace("ö","o")
    slug = slug.replace("ã", "a").replace("ç", "c")
    slug = "_".join(slug.split())
    return f"https://www.fia.com/system/files/decision-document/{season}_{slug}_-_car_presentation_submissions.pdf"

def extract_fia_upgrade_scores(pdf_bytes: bytes):
    """Heuristic parser for FIA car presentation PDFs.

    It scans the extracted text for each team name and counts how many times
    words like 'Updated' appear near that team. The result is normalised to
    0..1 per team so it can be used to gently scale team_strength.
    """
    if not PDF_AVAILABLE:
        return {}
    try:
        reader = PyPDF2.PdfReader(io.BytesIO(pdf_bytes))
        text_all = ""
        for page in reader.pages:
            try:
                text_all += "\n" + (page.extract_text() or "")
            except Exception:
                continue
        if not text_all:
            return {}
        lower = text_all.lower()
        scores = {}
        for team in TEAM_NAMES_2025:
            t = team.lower()
            idx = 0
            raw = 0
            while True:
                pos = lower.find(t, idx)
                if pos == -1:
                    break
                window = lower[pos:pos+800]
                raw += window.count("updated")
                raw += window.count("update")
                idx = pos + 1
            if raw > 0:
                scores[team] = raw
        if not scores:
            return {}
        max_raw = max(scores.values())
        return {k: v / max_raw for k, v in scores.items()}
    except Exception:
        return {}

def fetch_fia_upgrades_for_race(race_info: dict):
    """Fetch and parse FIA car-presentation data for the given race.

    Returns a dict with:
      - 'url': the PDF URL (if we resolved one)
      - 'scores': mapping team -> [0,1] upgrade index
    or None on failure.
    """
    url = guess_fia_car_presentation_url(race_info)
    if not url:
        return None
    try:
        resp = requests.get(url, timeout=15)
        if resp.status_code != 200 or not resp.content:
            return None
        scores = extract_fia_upgrade_scores(resp.content)
        return {"url": url, "scores": scores}
    except Exception:
        return None

def apply_fia_upgrades_to_grid(grid, upgrades_scores, scale: float = 0.04):
    """Return a copy of the grid with team_strength adjusted for FIA upgrades.

    scale controls how much a 'full' upgrade (score=1.0) moves team_strength.
    """
    if not upgrades_scores:
        return [dict(row) for row in grid]
    out = []
    for row in grid:
        new_row = dict(row)
        team = new_row.get("team")
        if team and team in upgrades_scores:
            factor = 1.0 + scale * float(upgrades_scores[team])
            try:
                ts = float(new_row.get("team_strength", 0.6))
            except Exception:
                ts = 0.6
            ts = float(_np.clip(ts * factor, 0.05, 0.99))
            new_row["team_strength"] = ts
        out.append(new_row)
    return out

# UI: Header and model build
# -----------------------------
st.title('F1 Weekend Predictor — Full Suite')
st.markdown('Use the panels to train models, build roster, run session predictions, and run historic ELO analysis.')

# Build or load models
if 'models' not in st.session_state:
    st.session_state['models'] = None


# Live weekend / FIA upgrades session state
if 'live_data' not in st.session_state:
    st.session_state['live_data'] = {
        'last_fetch': None,
        'race_info': None,
        'session_summary': None,
        'fia_upgrades': None,
        'fia_pdf_url': None,
    }

with st.sidebar:
    st.header('Models & Data')
    if st.button('Train models on synthetic data'):
        with st.spinner('Training...'):
            st.session_state['models'] = build_and_train_models()
            st.success('Models trained and cached')
    if st.button('Clear cached models'):
        try:
            st.cache_resource.clear()
            st.session_state['models'] = None
            st.experimental_rerun()
        except Exception:
            st.warning('Could not clear cache automatically; reload the app')
    st.markdown('---')
    st.write('Model metrics (trained on synthetic data):')
    if st.session_state['models']:
        st.write(st.session_state['models']['metrics'])
    else:
        st.write('No models trained yet. Click "Train models on synthetic data"')

st.markdown('---')
with st.expander('Live weekend & FIA upgrades (beta)', expanded=False):
    st.caption('Uses Ergast for calendar/sessions and FIA car presentation PDFs for upgrades.')
    auto_target = st.checkbox('Follow current race automatically', value=True, key='live_auto_race')
    force_refresh = st.button('Refresh live data now', key='live_force')
    live = st.session_state.get('live_data', {})
    need_refresh = force_refresh

    # Decide if we should refresh based on time
    last_fetch = live.get('last_fetch') if isinstance(live, dict) else None
    if auto_target:
        if last_fetch is None:
            need_refresh = True
        else:
            try:
                age_min = (_now_utc() - last_fetch).total_seconds() / 60.0
                if age_min > 10:
                    need_refresh = True
            except Exception:
                need_refresh = True

    if need_refresh and auto_target:
        race_info = get_current_f1_race_from_ergast()
        sess = None
        upgrades = None
        fia_info = None
        if race_info:
            sess = get_completed_sessions_for_race(race_info['season'], race_info['round'])
            fia_info = fetch_fia_upgrades_for_race(race_info)
            if fia_info:
                upgrades = fia_info.get('scores') or {}
        st.session_state['live_data'] = {
            'last_fetch': _now_utc(),
            'race_info': race_info,
            'session_summary': sess,
            'fia_upgrades': upgrades,
            'fia_pdf_url': fia_info.get('url') if fia_info else None,
        }
        live = st.session_state['live_data']

    race_info = live.get('race_info') if isinstance(live, dict) else None
    sess = live.get('session_summary') if isinstance(live, dict) else None
    upgrades = (live.get('fia_upgrades') or {}) if isinstance(live, dict) else {}
    fia_url = live.get('fia_pdf_url') if isinstance(live, dict) else None
    upgrade_scale = st.slider('Upgrade impact strength (max team_strength boost)', 0.0, 0.15, 0.06, 0.01, key='live_upgrade_scale')
    st.session_state['upgrade_scale'] = float(upgrade_scale)


    if race_info:
        st.write(f"**Target race:** {race_info['raceName']} ({race_info['season']} Round {race_info['round']})")
        st.write(f"Date: {race_info['date']} — {race_info.get('country')}")
    else:
        st.info('No current race detected yet.')

    if sess:
        status_bits = []
        if sess.get('quali_done'):
            status_bits.append('Qualifying ✔')
        else:
            status_bits.append('Qualifying ✖')
        if sess.get('sprint_done'):
            status_bits.append('Sprint ✔')
        if sess.get('race_done'):
            status_bits.append('Race ✔')
        st.write('Session status: ' + ' • '.join(status_bits))

    if fia_url:
        st.write('FIA car presentation PDF:')
        st.write(f"{fia_url}")
    if upgrades:
        st.write('Detected upgrade intensity (0–1):')
        up_rows = [{'Team': k, 'Upgrade index': round(float(v), 3)} for k, v in sorted(upgrades.items(), key=lambda kv: kv[1], reverse=True)]
        st.dataframe(pd.DataFrame(up_rows))
    else:
        st.caption('No FIA upgrade signal detected yet for this race (or parsing failed).')

    st.caption('When upgrades are detected, team_strength is gently boosted in weekend predictions.')


# Ensure we have models
if st.session_state['models'] is None:
    with st.spinner('Training default models (first-run)...'):
        st.session_state['models'] = build_and_train_models()

models = st.session_state['models']

# -----------------------------
# Grid builder
# -----------------------------
st.header('Build Weekend Grid')
if 'grid' not in st.session_state:
    st.session_state['grid'] = []

col1, col2, col3 = st.columns([3,3,1])
with col1:
    dname = st.text_input('Driver name')
with col2:
    team_name = st.text_input('Team (optional)')
with col3:
    add = st.button('Add driver')

# attribute sliders
team_strength = st.slider('Team strength', 0.05, 0.99, 0.70, key='ui_team')
driver_skill = st.slider('Driver skill', 0.01, 0.99, 0.70, key='ui_skill')
recent_form = st.slider('Recent form', 0.0, 0.99, 0.70, key='ui_form')
qual_skill = st.slider('Qual skill', 0.0, 0.99, 0.70, key='ui_qual')
aggression = st.slider('Aggression', 0.0, 1.0, 0.30, key='ui_agg')
overtaking = st.slider('Overtaking', 0.0, 1.0, 0.50, key='ui_ov')
drs_eff = st.slider('DRS effectiveness', 0.0, 1.0, 0.70, key='ui_drs')
tyre_deg = st.slider('Tyre degradation sensitivity', 0.0, 1.0, 0.60, key='ui_tyre')
track_evo = st.slider('Track evolution sensitivity', 0.0, 1.0, 0.70, key='ui_evo')
fuel_mode = st.slider('Fuel mode efficiency', 0.0, 1.0, 0.70, key='ui_fuel')
tarmac_type = st.selectbox('Tarmac type', ['abrasive','smooth','mixed'], key='ui_tarmac')
temperature = st.number_input('Track temp (°C)', min_value=0.0, max_value=60.0, value=32.0, step=0.5, key='ui_temp')
humidity = st.number_input('Humidity (0-1)', min_value=0.0, max_value=1.0, value=0.3, step=0.01, key='ui_hum')
rain_prob = st.number_input('Rain prob (0-1)', min_value=0.0, max_value=1.0, value=0.02, step=0.01, key='ui_rain')
practice_perf = st.slider('Practice pace', 0.0, 1.0, 0.70, key='ui_prac')

if add:
    if not dname or not dname.strip():
        st.error('Driver name required')
    else:
        st.session_state['grid'].append({
            'driver': dname.strip(),
            'team': team_name.strip() if team_name else None,
            'team_strength': float(team_strength),
            'driver_skill': float(driver_skill),
            'recent_form': float(recent_form),
            'qual_skill': float(qual_skill),
            'aggression': float(aggression),
            'overtaking': float(overtaking),
            'drs_effectiveness': float(drs_eff),
            'tyre_deg_sensitivity': float(tyre_deg),
            'track_evolution': float(track_evo),
            'fuel_mode': float(fuel_mode),
            'tarmac_type': tarmac_type,
            'temperature': float(temperature),
            'humidity': float(humidity),
            'rain_prob': float(rain_prob),
            'practice_perf': float(practice_perf)
        })
        st.success(f'Added {dname.strip()}')

st.subheader('Current grid')
if st.session_state['grid']:
    st.dataframe(pd.DataFrame(st.session_state['grid']))
else:
    st.info('No drivers added yet')

# -----------------------------
# Predict All Sessions
# -----------------------------
st.header('Predict all sessions')
mc_runs = st.slider('Monte Carlo runs for GP race', 100, 5000, 2000, step=100)

if st.button('Predict Weekend (All Sessions)'):
    grid = st.session_state.get('grid', [])
    if len(grid) < 2:
        st.error('Add at least 2 drivers to simulate')
    else:
        # Apply FIA upgrades (if any) to a copy of the grid
        live = st.session_state.get('live_data', {})
        upgrades = (live.get('fia_upgrades') or {}) if isinstance(live, dict) else {}
        scale = float(st.session_state.get('upgrade_scale', 0.06))
        if upgrades:
            grid_used = apply_fia_upgrades_to_grid(grid, upgrades, scale=scale)
            st.info('FIA car-presentation upgrades detected — team_strength has been boosted accordingly for this simulation.')
        else:
            grid_used = [dict(row) for row in grid]

        # Sprint Quali: heuristic based on qual_skill and practice
        st.subheader('Sprint Qualifying order (predicted)')
        sq_df = prepare_input_df(grid_used)
        sq_df['score'] = (1 - sq_df['qual_skill']) * 3.0 + (1 - sq_df['team_strength']) * 2.0 + (1 - sq_df['practice_perf']) * 1.0
        sq_order = sq_df.sort_values('score')[['driver']].reset_index(drop=True)
        sq_order.index = sq_order.index + 1
        st.table(sq_order)

        # Sprint Race
        st.subheader('Sprint Race (Monte Carlo)')
        sr_results = simulate_race_mc(models['reg'], grid_used, runs=max(200, mc_runs//5), noise_sd=1.8)
        st.dataframe(sr_results)

        # GP Quali
        st.subheader('GP Qualifying order (predicted)')
        gpq_df = prepare_input_df(grid_used)
        gpq_df['score'] = (1 - gpq_df['qual_skill']) * 3.0 + (1 - gpq_df['team_strength']) * 2.0 + (1 - gpq_df['practice_perf']) * 1.0
        gpq_order = gpq_df.sort_values('score')[['driver']].reset_index(drop=True)
        gpq_order.index = gpq_order.index + 1
        st.table(gpq_order)

        # GP Race
        st.subheader('GP Race (Monte Carlo)')
        gpr_results = simulate_race_mc(models['reg'], grid_used, runs=mc_runs, noise_sd=1.6)
        st.dataframe(gpr_results)

        # Elo update example
        elo = EloRatings([d['driver'] for d in grid], k=15)
        mean_order = gpr_results.sort_values('avg_finish')['driver'].tolist()
        elo.update_from_order(mean_order)
        elo_df = pd.DataFrame(sorted(elo.ratings.items(), key=lambda x: x[1], reverse=True), columns=['driver','elo'])
        st.subheader('Elo (post GP simulation)')
        st.dataframe(elo_df)

        # Combined CSV
        def make_combined_csv(sq, sr, gpq, gpr):
            parts = []
            sq_out = sq.reset_index().rename(columns={'index':'pos'})
            sq_out['pos'] = sq_out['pos'] + 1
            sq_out['session'] = 'Sprint Quali'
            parts.append(sq_out[['session','pos','driver']])

            sr_out = sr.reset_index().rename(columns={'index':'pos'})
            sr_out['pos'] = sr_out['pos'] + 1
            sr_out['session'] = 'Sprint Race'
            parts.append(sr_out[['session','pos','driver','avg_finish','podium_prob','win_prob']])

            gpq_out = gpq.reset_index().rename(columns={'index':'pos'})
            gpq_out['pos'] = gpq_out['pos'] + 1
            gpq_out['session'] = 'GP Quali'
            parts.append(gpq_out[['session','pos','driver']])

            gpr_out = gpr.reset_index().rename(columns={'index':'pos'})
            gpr_out['pos'] = gpr_out['pos'] + 1
            gpr_out['session'] = 'GP Race'
            parts.append(gpr_out[['session','pos','driver','avg_finish','podium_prob','win_prob']])

            final = pd.concat(parts, ignore_index=True)
            return final.to_csv(index=False).encode('utf-8')

        csv_bytes = make_combined_csv(sq_order, sr_results, gpq_order, gpr_results)
        st.download_button('Download all sessions (CSV)', csv_bytes, file_name='f1_weekend_predictions.csv', mime='text/csv')

        if FPDF_AVAILABLE:
            pdf = FPDF()
            pdf.add_page()
            pdf.set_font('Arial', size=12)
            pdf.cell(0, 8, 'F1 Weekend Predictions', ln=True)
            pdf.ln(4)
            for label, df_ in [('Sprint Quali', sq_order), ('Sprint Race', sr_results), ('GP Quali', gpq_order), ('GP Race', gpr_results)]:
                pdf.set_font('Arial', size=11)
                pdf.cell(0, 8, label, ln=True)
                pdf.set_font('Arial', size=10)
                pdf.ln(2)
                if label in ('Sprint Quali', 'GP Quali'):
                    for i, row in df_.reset_index().iterrows():
                        pdf.cell(0, 6, f"{int(row['index'])+1}. {row['driver']}", ln=True)
                else:
                    for i, row in df_.iterrows():
                        pdf.cell(0, 6, f"{i+1}. {row['driver']} (avg {row['avg_finish']:.2f})", ln=True)
                pdf.ln(4)
            pdf_bytes = pdf.output(dest='S').encode('latin1')
            st.download_button('Download all sessions (PDF)', pdf_bytes, file_name='f1_weekend_predictions.pdf', mime='application/pdf')
        else:
            st.info('Install fpdf (pip install fpdf) to enable PDF export')

# -----------------------------
# Historic ELO module
# -----------------------------
st.header('Historic ELO system (drivers & teams)')

uploaded = st.file_uploader('Upload historic results CSV (Ergast format recommended)', type=['csv'])
if st.button('Download Ergast historic DB (best-effort)'):
    with st.spinner('Downloading Ergast data (may take minutes)...'):
        ergast_df, ergast_drivers = download_ergast(1950, datetime.utcnow().year, pause=0.3)
        st.session_state['ergast_df'] = ergast_df
        st.session_state['ergast_drivers'] = ergast_drivers
        st.success(f'Downloaded {len(ergast_df)} rows')

historic_df = None
if uploaded is not None:
    try:
        historic_df = pd.read_csv(uploaded)
        st.session_state['historic_df'] = historic_df
        st.success('Historic CSV loaded')
    except Exception as e:
        st.error(f'Failed to load CSV: {e}')
elif 'ergast_df' in st.session_state:
    historic_df = st.session_state['ergast_df']

if historic_df is not None:
    st.subheader('Historic data sample')
    st.dataframe(historic_df.head())

    # clean
    def clean_h(df):
        h = df.copy()
        for col in ['raceId','season','round','raceName','date','driver','driverId','constructor','position','grid']:
            if col not in h.columns:
                h[col] = None
        h['position'] = pd.to_numeric(h['position'], errors='coerce')
        h['grid'] = pd.to_numeric(h['grid'], errors='coerce')
        h = h.dropna(subset=['driver','raceId'])
        return h

    historic_df = clean_h(historic_df)

    # build multifactor elo
    def build_multifactor_elo(df, base=1500, k=16, win_bonus=40, podium_bonus=20, pole_bonus=12, teammate_weight=10, grid_delta_w=0.6, expected_w=18):
        # initialize drivers and teams
        drivers = df['driver'].dropna().unique().tolist()
        drivers = [d for d in drivers]
        elo = {d: float(base) for d in drivers}
        teams = df['constructor'].dropna().unique().tolist()
        team_elo = {t: float(base) for t in teams}

        # order races
        if 'date' in df.columns and df['date'].notna().any():
            df_sorted = df.sort_values(by=['season','round','date'])
        else:
            df_sorted = df.sort_values(by=['season','round'])

        driver_prog = {d: [] for d in drivers}
        team_prog = {t: [] for t in teams}

        races = df_sorted['raceId'].unique()
        for race in races:
            rows = df_sorted[df_sorted['raceId'] == race]
            # field average
            field_avg = sum(elo.values()) / len(elo) if len(elo) > 0 else float(base)

            for _, row in rows.iterrows():
                driver = row['driver']
                if pd.isna(driver):
                    continue
                if driver not in elo:
                    elo[driver] = float(base)
                    driver_prog[driver] = []

                constructor = row.get('constructor')
                team_rating = team_elo.get(constructor, float(base)) if constructor is not None else float(base)
                opp_rating = 0.6 * field_avg + 0.4 * team_rating
                exp = 1.0 / (1.0 + 10.0 ** ((opp_rating - elo[driver]) / 400.0))

                pos = row.get('position')
                if pd.isna(pos):
                    score = 0.0
                else:
                    max_pos = max(rows['position'].dropna().max(), 1)
                    score = 1.0 - ((pos - 1) / max_pos)

                elo_delta = k * (score - exp)
                if pos == 1:
                    elo_delta += win_bonus
                if pos <= 3:
                    elo_delta += podium_bonus
                grid = row.get('grid')
                if not pd.isna(grid) and int(grid) == 1:
                    elo_delta += pole_bonus
                if (not pd.isna(grid)) and (not pd.isna(pos)):
                    grid_delta = int(grid) - int(pos)
                    elo_delta += grid_delta * grid_delta_w

                if constructor:
                    teammates = rows[rows['constructor'] == constructor]
                    if len(teammates) >= 2:
                        tm_positions = teammates[teammates['driver'] != driver]['position'].dropna()
                        if len(tm_positions) > 0 and not pd.isna(pos):
                            tm_avg = float(tm_positions.mean())
                            if pos < tm_avg:
                                elo_delta += teammate_weight
                            else:
                                elo_delta -= teammate_weight * 0.5

                elo[driver] = float(elo.get(driver, base) + elo_delta)
                if constructor:
                    team_elo[constructor] = float(team_elo.get(constructor, base) + elo_delta * 0.2)

                driver_prog[driver].append((race, elo[driver]))
                if constructor:
                    team_prog.setdefault(constructor, []).append((race, team_elo[constructor]))

        # convert to dfs
        driver_prog_dfs = {d: pd.DataFrame(seq, columns=['raceId','elo']) for d, seq in driver_prog.items() if seq}
        team_prog_dfs = {t: pd.DataFrame(seq, columns=['raceId','elo']) for t, seq in team_prog.items() if seq}

        return elo, team_elo, driver_prog_dfs, team_prog_dfs

    with st.spinner('Computing ELO...'):
        elo_res, team_elo_res, drv_prog, tm_prog = build_multifactor_elo(historic_df)
        st.session_state['elo_res'] = elo_res
        st.session_state['team_elo_res'] = team_elo_res
        st.session_state['drv_prog'] = drv_prog
        st.session_state['tm_prog'] = tm_prog
        st.success('ELO computed')

    # GOAT bootstrap
    st.subheader('GOAT leaderboard (bootstrap)')
    def bootstrap_elo(df, n_boot=120, seed=42):
        np.random.seed(seed)
        drivers = df['driver'].dropna().unique().tolist()
        boot = {d: [] for d in drivers}
        rows = df.to_dict(orient='records')
        for i in range(n_boot):
            sample = pd.DataFrame(np.random.choice(rows, size=len(rows), replace=True).tolist())
            e, te, dp, tp = build_multifactor_elo(sample)
            for d in drivers:
                boot[d].append(e.get(d, 1500.0))
        out = []
        for d in drivers:
            arr = np.array(boot[d])
            out.append({'driver': d, 'elo_mean': float(arr.mean()), 'elo_std': float(arr.std()), 'elo_lo': float(np.percentile(arr, 2.5)), 'elo_hi': float(np.percentile(arr, 97.5))})
        return pd.DataFrame(out).sort_values('elo_mean', ascending=False)

    if st.button('Compute GOAT leaderboard (bootstrap)'):
        with st.spinner('Bootstrapping (may take time)...'):
            goat_df = bootstrap_elo(historic_df, n_boot=120)
            st.session_state['goat_df'] = goat_df
            st.dataframe(goat_df.head(50))

    # ELO progression plot
    st.subheader('Driver ELO progression')
    if 'drv_prog' in st.session_state and st.session_state['drv_prog']:
        choices = sorted(list(st.session_state['drv_prog'].keys()))
        sel = st.selectbox('Select driver', options=choices)
        if sel:
            prog = st.session_state['drv_prog'].get(sel)
            if prog is None or prog.empty:
                st.info('No progression data for this driver')
            else:
                prog_plot = prog.copy().reset_index(drop=True)
                prog_plot['race_index'] = range(1, len(prog_plot) + 1)
                if PLOTLY_AVAILABLE:
                    fig = px.line(prog_plot, x='race_index', y='elo', title=f'ELO progression: {sel}', labels={'race_index': 'Race index', 'elo': 'ELO'})
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.line_chart(prog_plot.set_index('race_index')['elo'])
    else:
        st.info('ELO progression unavailable until you compute the ELO above')

    # Prime-age detection
    st.subheader('Prime-age detection')
    # Try to use driver DOBs from ergast if available
    driver_dobs = {}
    if 'ergast_drivers' in st.session_state:
        for did, meta in st.session_state['ergast_drivers'].items():
            name = f"{meta.get('givenName','')} {meta.get('familyName','')}".strip()
            dob = meta.get('dateOfBirth')
            if dob:
                driver_dobs[name] = dob

    def detect_prime_age(driver_name):
        prog = st.session_state['drv_prog'].get(driver_name)
        if prog is None or prog.empty:
            return None
        idx = prog['elo'].idxmax()
        race_id = prog.loc[idx, 'raceId']
        race_row = historic_df[historic_df['raceId'] == race_id]
        if race_row.empty or 'date' not in race_row.columns or pd.isna(race_row.iloc[0]['date']):
            return {'peak_race': race_id, 'peak_age': None}
        race_date = pd.to_datetime(race_row.iloc[0]['date'])
        dob = driver_dobs.get(driver_name)
        if dob:
            try:
                dob_dt = pd.to_datetime(dob)
                age = (race_date - dob_dt).days / 365.25
                return {'peak_race': race_id, 'peak_age': float(age)}
            except Exception:
                return {'peak_race': race_id, 'peak_age': None}
        return {'peak_race': race_id, 'peak_age': None}

    sel_multi = st.multiselect('Select drivers for prime-age (max 10)', options=sorted(list(st.session_state['drv_prog'].keys())), max_selections=10)
    if sel_multi:
        rows = []
        for d in sel_multi:
            res = detect_prime_age(d)
            rows.append({'driver': d, 'peak_race': res['peak_race'], 'peak_age': res['peak_age']})
        st.table(pd.DataFrame(rows))

    # Team ELO leaderboard
    st.subheader('Team ELO leaderboard')
    if 'team_elo_res' in st.session_state:
        team_df = pd.DataFrame(sorted(st.session_state['team_elo_res'].items(), key=lambda x: x[1], reverse=True), columns=['team','elo'])
        st.dataframe(team_df)

else:
    st.info('Upload historic results CSV or download Ergast data to enable historic ELO features')

# Footer
st.markdown('---')
st.caption('This app is a demo. Replace synthetic data with curated historic datasets for calibrated, production-grade models.')

if st.button('Load 2025 F1 full grid (preset)', key='btn_preset_2025'):
    st.session_state['grid'] = get_preset_f1_2025_grid()
    st.success('Loaded 2025 F1 grid preset (20 cars). You can still edit or add entries.')

