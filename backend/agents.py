from data_processor import summary_stats, filter_data
from ml_predictor import detect_anomalies, forecast_trend, recommend_actions
from rag_engine import RAGEngine


class Orchestrator:
    def __init__(self, df):
        self.df = df
        self.rag = RAGEngine(df)

    def full_analysis(self, question=None, ward=None, category=None, status=None):
        filtered = filter_data(self.df, ward, category, status)
        if filtered.empty:
            filtered = self.df
        stats = summary_stats(filtered)
        anomalies = detect_anomalies(filtered)
        forecast = forecast_trend(filtered, category)
        recs = recommend_actions(filtered)
        answer = self.rag.answer(question, stats) if question else None
        return {
            "stats": stats, "anomalies": anomalies, "forecast": forecast,
            "recommendations": recs, "answer": answer,
            "charts": {
                "category": stats["by_category"],
                "ward": stats["by_ward"],
                "status": stats["by_status"],
                "trend": forecast["forecast"],
            },
        }
