# F1 Weekend Predictor — Upcoming Race Aware

This Streamlit app:

- Predicts full F1 weekends (Sprint + GP).
- Uses Ergast to detect the *current or next* race in the calendar and shows it at the top.
- Uses that race info as the "target" for weekend predictions (captioned above results).
- Ensures all position-based lists shown in the UI start from 1, not 0.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```
