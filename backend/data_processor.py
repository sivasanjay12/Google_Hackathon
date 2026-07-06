"""Loads and cleans civic-complaints data."""
import pandas as pd

DATA_PATH = "data/sample_data.csv"

def load_data(path: str = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"])
    df["resolution_days"] = pd.to_numeric(df["resolution_days"], errors="coerce")
    df["satisfaction"] = pd.to_numeric(df["satisfaction"], errors="coerce")
    return df

def summary_stats(df: pd.DataFrame) -> dict:
    return {
        "total": len(df),
        "by_category": df["category"].value_counts().to_dict(),
        "by_ward": df["ward"].value_counts().to_dict(),
        "by_status": df["status"].value_counts().to_dict(),
        "avg_resolution_days": round(df["resolution_days"].mean(), 2),
        "avg_satisfaction": round(df["satisfaction"].mean(), 2),
    }

def filter_data(df: pd.DataFrame, ward=None, category=None, status=None) -> pd.DataFrame:
    out = df
    if ward: out = out[out["ward"] == ward]
    if category: out = out[out["category"] == category]
    if status: out = out[out["status"] == status]
    return out
