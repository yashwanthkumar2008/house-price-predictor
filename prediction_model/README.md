# House Price Prediction App (AI/ML Task 4: Create a Prediction Model)

A small full-stack ML project: a trained scikit-learn model, a responsive Streamlit UI and SQLite storage.

## Features
- Trains and compares 3 models (Linear Regression, Random Forest, Gradient Boosting); saves the best by R².
- Responsive layout (columns, tabs, mobile CSS), custom gradient styling, result card.
- Frontend logic: form inputs, validation warning, spinner, instant result.
- Database integration: every prediction saved to SQLite; History tab with stats, CSV download, clear button.
- Model info tab: metrics table and feature importance chart.

## Run
```bash
pip install -r requirements.txt
python train.py          # optional: app trains automatically on first run
streamlit run app.py
```

## Use a real dataset
Put a CSV at `data/houses.csv` with columns:
`area_sqft, bedrooms, bathrooms, age_years, distance_city_km, garage, furnished, price`, then rerun `python train.py`.
Without it, a synthetic dataset is generated.

## Structure
```
app.py        Streamlit UI
train.py      training + evaluation
data_gen.py   dataset loader / synthetic generator
db.py         SQLite layer
model/        saved model + metrics.json
data/         predictions.db (created at runtime)
```
