"""Forecasting, anomaly detection, recommendation scoring."""
import pandas as pd, numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LinearRegression

def detect_anomalies(df: pd.DataFrame) -> list:
    """Flag ward+category combos with abnormal complaint volume/resolution time."""
    grp = df.groupby(["ward", "category"]).agg(
        count=("id", "count"), avg_res=("resolution_days", "mean")
    ).reset_index().fillna(0)
    if len(grp) < 5:
        return []
    X = grp[["count", "avg_res"]].values
    model = IsolationForest(contamination=0.1, random_state=42).fit(X)
    grp["anomaly"] = model.predict(X)
    flagged = grp[grp["anomaly"] == -1]
    return flagged.drop(columns="anomaly").to_dict("records")

def forecast_trend(df: pd.DataFrame, category: str = None, periods: int = 30) -> dict:
    """Simple linear trend forecast of daily complaint counts."""
    d = df if not category else df[df["category"] == category]
    daily = d.groupby(d["date"].dt.date).size().reset_index(name="count")
    if len(daily) < 3:
        return {"forecast": [], "trend": "insufficient_data"}
    daily["t"] = np.arange(len(daily))
    model = LinearRegression().fit(daily[["t"]], daily["count"])
    future_t = np.arange(len(daily), len(daily) + periods).reshape(-1, 1)
    preds = model.predict(future_t).clip(min=0)
    slope = model.coef_[0]
    return {
        "forecast": [round(p, 1) for p in preds],
        "trend": "increasing" if slope > 0.01 else "decreasing" if slope < -0.01 else "stable",
        "slope": round(float(slope), 3),
    }

def recommend_actions(df: pd.DataFrame) -> list:
    """Rule-based + data-driven recommendations tailored to 12 Smart City Solution Areas."""
    recs = []
    
    # 1. Ward-specific resolution warnings
    stats = df.groupby("ward")["resolution_days"].mean().sort_values(ascending=False)
    for ward, val in stats.head(2).items():
        if pd.notna(val):
            recs.append(f"{ward}: high response time ({val:.1f} days average) — dispatch extra coordination staff.")
            
    # 2. Category-specific smart solutions
    cat_counts = df["category"].value_counts()
    if not cat_counts.empty:
        top_cat = cat_counts.idxmax()
        templates = {
            "Urban Mobility": "optimize transit schedules, repair major corridors, and expand public EV charging infrastructure.",
            "Public Safety": "increase neighborhood lighting patrols, verify fire hydrants, and run school zone safety audits.",
            "Healthcare Access": "deploy mobile wellness clinics, restock vaccines, and verify AED availability in public lobbies.",
            "Education & Learning": "expand library study hours, launch adult digital literacy workshops, and repair STEM lab stations.",
            "Environmental Sustainability": "deploy air quality sensors, inspect public parks' irrigation systems, and plan tree plantings.",
            "Waste Management": "increase smart bin pickup frequency, clear illegal dump sites, and organize e-waste recycling events.",
            "Energy & Utilities": "conduct smart grid load audits, speed up solar permits, and accelerate street lamp LED retrofits.",
            "Citizen Engagement": "host town halls for zoning reviews, resolve portal login issues, and translate feedback forms.",
            "Accessibility & Inclusion": "repair cracked metro wheelchair ramps, restore audible crosswalk signals, and audit public website contrast.",
            "Disaster Response": "reinforce flood sandbag barriers, service emergency backup generators, and update evacuation signage.",
            "Tourism & Local Economy": "fast-track merchant outdoor dining permits, clean historic monuments, and reboot tourist kiosks.",
            "Community Support": "replenish food pantry inventory, integrate shelter capacity sensors, and recruit youth mentors."
        }
        solution = templates.get(top_cat, "prioritize preventive maintenance and resource allocation.")
        recs.append(f"'{top_cat}' is the most active solution area ({cat_counts.max()} events) — {solution}")
        
    # 3. Pending workflow metrics
    pending_pct = (df["status"] == "Pending").mean() * 100
    if pending_pct > 15:
        recs.append(f"{pending_pct:.1f}% of city requests are pending — review staffing SLAs and operational bottlenecks.")
        
    # 4. Satisfaction audit
    low_sat = df[df["satisfaction"] <= 2]
    if len(low_sat) > 0:
        recs.append(f"{len(low_sat)} resolved cases reported low citizen satisfaction — audit service quality.")
        
    return recs

