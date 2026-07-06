from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from dotenv import load_dotenv
from data_processor import load_data, summary_stats
from ml_predictor import detect_anomalies, forecast_trend, recommend_actions
from agents import Orchestrator

load_dotenv()
app = FastAPI(title="CityPulse Decision Intelligence")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

df = load_data("../data/sample_data.csv")
orch = Orchestrator(df)


class Query(BaseModel):
    question: str
    ward: str | None = None
    category: str | None = None
    status: str | None = None


@app.get("/api/status")
def status():
    return {"status": "ok", "rows": len(df)}


@app.post("/query")
def query(q: Query):
    return orch.full_analysis(q.question, q.ward, q.category, q.status)


@app.get("/insights")
def insights():
    return summary_stats(df)


@app.get("/predict")
def predict(category: str | None = None, periods: int = 30):
    return forecast_trend(df, category, periods)


@app.get("/anomalies")
def anomalies():
    return detect_anomalies(df)


@app.get("/recommend")
def recommend():
    return recommend_actions(df)


@app.get("/filters")
def filters():
    return {
        "wards": sorted(df["ward"].unique().tolist()),
        "categories": sorted(df["category"].unique().tolist()),
        "statuses": sorted(df["status"].unique().tolist()),
    }


app.mount("/", StaticFiles(directory="../frontend", html=True), name="frontend")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8080)
