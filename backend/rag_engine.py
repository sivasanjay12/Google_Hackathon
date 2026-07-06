"""Lightweight RAG: TF-IDF retrieval over complaint records + Gemini generation."""
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    import google.generativeai as genai
    GEMINI_OK = bool(os.getenv("GEMINI_API_KEY"))
    if GEMINI_OK:
        genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
except ImportError:
    GEMINI_OK = False


class RAGEngine:
    def __init__(self, df):
        self.df = df
        docs = (df["category"] + " " + df["ward"] + " " + df["description"]).tolist()
        self.vec = TfidfVectorizer(stop_words="english").fit(docs)
        self.matrix = self.vec.transform(docs)

    def retrieve(self, query: str, k: int = 5):
        qv = self.vec.transform([query])
        sims = cosine_similarity(qv, self.matrix).flatten()
        idx = sims.argsort()[-k:][::-1]
        return self.df.iloc[idx]

    def answer(self, query: str, stats: dict) -> str:
        context_rows = self.retrieve(query)
        context = "\n".join(
            f"- {r.date.date()} {r.category} in {r.ward}, status={r.status}"
            for r in context_rows.itertuples()
        )
        prompt = (
            f"You are a civic data analyst. Dataset stats: {stats}\n"
            f"Relevant records:\n{context}\n\nQuestion: {query}\nAnswer concisely with data-backed insight."
        )
        if GEMINI_OK:
            model = genai.GenerativeModel("gemini-1.5-flash")
            resp = model.generate_content(prompt)
            return resp.text
        # fallback heuristic answer if no API key configured
        return (
            f"[offline mode] Based on {len(context_rows)} matching records, "
            f"most relevant category is '{context_rows['category'].mode()[0]}' "
            f"in ward '{context_rows['ward'].mode()[0]}'. Set GEMINI_API_KEY for full NL answers."
        )
