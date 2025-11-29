# F1 Weekend Predictor — Live Streamlit App

This is a Streamlit web app for F1 weekend predictions, Monte Carlo simulations,
and historic driver/team ELO analysis.

## New live features

- Follows the current F1 calendar using the Ergast API (best-effort).
- Shows which sessions (qualifying / sprint / race) have been completed.
- Automatically tries to fetch FIA "Car Presentation Submissions" PDFs for the
  current race and derives a per-team **upgrade index (0–1)**.
- When upgrades are detected, each team's `team_strength` is gently boosted
  in the weekend prediction engine.

All upgrade data is sourced **only from FIA documents** (best-effort URL
guessing based on race name and year). If the FIA structure changes or a
particular race does not have a car-presentation PDF, the app will simply
fall back to running without upgrade boosts.

## Local setup

1. Ensure you have **Python 3.9+** installed.
2. Create and activate a virtual environment (optional but recommended):

   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Run the app:

   ```bash
   streamlit run app.py
   ```

5. Your browser should open at `http://localhost:8501`.

## Deploying as a web app (e.g. Streamlit Cloud)

1. Put `app.py` and `requirements.txt` in a GitHub repository.
2. On Streamlit Cloud, create a new app and point it at that repo.
3. Choose `app.py` as the main file and deploy.

The app will:
- Auto-refresh live race + upgrade info when you open the **Live weekend & FIA
  upgrades (beta)** expander in the sidebar and/or press the refresh button.
- Use any detected FIA upgrade indices when you press **Predict Weekend (All Sessions)**.
