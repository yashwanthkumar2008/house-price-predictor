"""SQLite persistence for prediction history."""
import os, sqlite3
from contextlib import closing
import pandas as pd

DB_PATH = os.path.join(os.path.dirname(__file__), "data", "predictions.db")


def _conn():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    return sqlite3.connect(DB_PATH)


def init_db():
    with closing(_conn()) as c:
        c.execute("""CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP,
            area_sqft REAL, bedrooms INTEGER, bathrooms INTEGER, age_years REAL,
            distance_city_km REAL, garage INTEGER, furnished INTEGER,
            predicted_price REAL)""")
        c.commit()


def save_prediction(inputs: dict, price: float):
    cols = ["area_sqft", "bedrooms", "bathrooms", "age_years", "distance_city_km", "garage", "furnished"]
    with closing(_conn()) as c:
        c.execute(f"INSERT INTO predictions ({','.join(cols)},predicted_price) VALUES ({','.join('?'*8)})",
                  [inputs[k] for k in cols] + [float(price)])
        c.commit()


def get_history(limit=50) -> pd.DataFrame:
    with closing(_conn()) as c:
        return pd.read_sql_query("SELECT * FROM predictions ORDER BY id DESC LIMIT ?", c, params=(limit,))


def clear_history():
    with closing(_conn()) as c:
        c.execute("DELETE FROM predictions")
        c.commit()
