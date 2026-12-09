"""Dataset loader. Uses data/houses.csv if present, otherwise generates a
realistic synthetic housing dataset (so the project runs fully offline).
To use a real dataset, drop a CSV at data/houses.csv with the columns in FEATURES + 'price'."""
import os
import numpy as np
import pandas as pd

FEATURES = ["area_sqft", "bedrooms", "bathrooms", "age_years", "distance_city_km", "garage", "furnished"]
TARGET = "price"
CSV_PATH = os.path.join(os.path.dirname(__file__), "data", "houses.csv")


def generate(n=3000, seed=42):
    rng = np.random.default_rng(seed)
    area = rng.normal(1600, 550, n).clip(400, 4500)
    bedrooms = np.clip(np.round(area / 600 + rng.normal(0, 0.7, n)), 1, 6)
    bathrooms = np.clip(np.round(bedrooms * 0.7 + rng.normal(0, 0.5, n)), 1, 5)
    age = rng.uniform(0, 50, n)
    dist = rng.gamma(3, 4, n).clip(0.5, 45)
    garage = rng.integers(0, 2, n)
    furnished = rng.integers(0, 2, n)
    price = (
        25_000
        + area * 95
        + bedrooms * 6_000
        + bathrooms * 9_000
        - age * 1_100
        - dist * 2_300
        + garage * 14_000
        + furnished * 8_000
        + (area / 1000) ** 2 * 7_000
        + rng.normal(0, 14_000, n)
    ).clip(30_000)
    return pd.DataFrame({
        "area_sqft": area.round(0), "bedrooms": bedrooms.astype(int), "bathrooms": bathrooms.astype(int),
        "age_years": age.round(1), "distance_city_km": dist.round(1),
        "garage": garage, "furnished": furnished, "price": price.round(0),
    })


def load():
    if os.path.exists(CSV_PATH):
        return pd.read_csv(CSV_PATH)
    return generate()
