from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .ai_service import AITravelPlanner
from .collectors import CollectorConfig, CollectorManager
from .data_pipeline import MultiSourceIntegrator
from .evaluation import build_baseline_predictions, evaluate_model
from .feature_pipeline import FeaturePipeline
from .recommender import HybridRecommender

app = FastAPI(title="Xian Tourism Content-Sentiment Recsys", version="0.1.0")
WEB_INDEX_PATH = Path(__file__).resolve().parents[1] / "web" / "index.html"


class RecommendRequest(BaseModel):
    user_id: str
    top_k: int = 10
    lat: float | None = None
    lon: float | None = None
    district: str | None = None


class PlanRequest(BaseModel):
    user_id: str
    days: int = 2
    budget: float = 1200.0
    lat: float | None = None
    lon: float | None = None
    district: str | None = None
    top_k: int = 10


class EvalRequest(BaseModel):
    users: list[str] = Field(default_factory=lambda: ["u1", "u2", "u3"])
    ground_truth: dict[str, list[str]] = Field(default_factory=dict)


STATE: dict[str, Any] = {
    "spot_df": pd.DataFrame(),
    "feature_df": pd.DataFrame(),
    "behavior_df": pd.DataFrame(),
    "tfidf": np.zeros((0, 0)),
    "recommender": None,
    "planner": AITravelPlanner(),
}


def _ensure_recommender() -> HybridRecommender:
    rec = STATE.get("recommender")
    if rec is None:
        raise HTTPException(status_code=400, detail="模型尚未构建，请先调用 /pipeline/build")
    return rec


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/", response_class=HTMLResponse)
def dashboard() -> str:
    if WEB_INDEX_PATH.exists():
        return WEB_INDEX_PATH.read_text(encoding="utf-8")
    return "<h3>Dashboard file not found.</h3>"


@app.get("/dashboard/summary")
def dashboard_summary() -> dict[str, Any]:
    spot_df: pd.DataFrame = STATE["spot_df"]
    feature_df: pd.DataFrame = STATE["feature_df"]
    behavior_df: pd.DataFrame = STATE["behavior_df"]

    if spot_df.empty:
        return {
            "built": False,
            "stats": {
                "spot_count": 0,
                "feature_count": 0,
                "behavior_count": 0,
                "avg_score": 0.0,
                "avg_sentiment": 0.0,
            },
            "source_distribution": [],
            "district_top": [],
        }

    source_distribution = (
        spot_df["source"].fillna("unknown").astype(str).value_counts().reset_index().values.tolist()
        if "source" in spot_df.columns
        else []
    )
    district_top = (
        spot_df["district"].fillna("未知").astype(str).value_counts().head(10).reset_index().values.tolist()
        if "district" in spot_df.columns
        else []
    )
    avg_score = (
        float(pd.to_numeric(spot_df.get("score", pd.Series(dtype=float)), errors="coerce").dropna().mean())
        if "score" in spot_df.columns
        else 0.0
    )
    avg_sentiment = (
        float(pd.to_numeric(feature_df.get("sentiment_mean", pd.Series(dtype=float)), errors="coerce").dropna().mean())
        if "sentiment_mean" in feature_df.columns
        else 0.0
    )
    return {
        "built": True,
        "stats": {
            "spot_count": int(len(spot_df)),
            "feature_count": int(len(feature_df)),
            "behavior_count": int(len(behavior_df)),
            "avg_score": round(avg_score if not np.isnan(avg_score) else 0.0, 3),
            "avg_sentiment": round(avg_sentiment if not np.isnan(avg_sentiment) else 0.0, 3),
        },
        "source_distribution": [{"name": x[0], "value": int(x[1])} for x in source_distribution],
        "district_top": [{"name": x[0], "value": int(x[1])} for x in district_top],
    }


@app.post("/pipeline/build")
def build_pipeline() -> dict[str, Any]:
    integrator = MultiSourceIntegrator()
    export_paths = integrator.export()
    spot_df = pd.read_csv(export_paths["spots"])
    source_map_df = pd.read_csv(export_paths["source_map"])

    fp = FeaturePipeline()
    feature_df, tfidf = fp.build_features(spot_df)
    feature_paths = fp.save_artifacts(feature_df, tfidf)

    behavior_df = integrator.load_behavior(source_map_df)
    rec = HybridRecommender(spot_df=spot_df, feature_df=feature_df, tfidf_vectors=tfidf, behavior_df=behavior_df)

    STATE["spot_df"] = spot_df
    STATE["feature_df"] = feature_df
    STATE["behavior_df"] = behavior_df
    STATE["tfidf"] = tfidf
    STATE["recommender"] = rec
    return {
        "message": "pipeline built",
        "spot_rows": int(len(spot_df)),
        "feature_rows": int(len(feature_df)),
        "behavior_rows": int(len(behavior_df)),
        "artifacts": {k: str(v) for k, v in {**export_paths, **feature_paths}.items()},
    }


@app.post("/collect/run")
def collect_run() -> dict[str, Any]:
    manager = CollectorManager(CollectorConfig())
    outputs = manager.run_all()
    return {"message": "collect finished", "outputs": {k: str(v) for k, v in outputs.items()}}


@app.post("/recommend")
def recommend(req: RecommendRequest) -> dict[str, Any]:
    rec = _ensure_recommender()
    constraints = {"lat": req.lat, "lon": req.lon, "district": req.district}
    items = rec.recommend(user_id=req.user_id, user_constraints=constraints, top_k=req.top_k)
    return {"user_id": req.user_id, "count": len(items), "items": items}


@app.post("/ai/plan")
def ai_plan(req: PlanRequest) -> dict[str, Any]:
    rec = _ensure_recommender()
    constraints = {"days": req.days, "budget": req.budget, "lat": req.lat, "lon": req.lon, "district": req.district}
    items = rec.recommend(user_id=req.user_id, user_constraints=constraints, top_k=req.top_k)
    plan = STATE["planner"].explain_and_plan(recommendations=items, constraints=constraints)
    return {"recommendations": items, "ai_plan": plan.model_dump()}


@app.post("/evaluation/offline")
def offline_eval(req: EvalRequest) -> dict[str, Any]:
    rec = _ensure_recommender()
    users = req.users
    prediction_map = {}
    for user in users:
        items = rec.recommend(user_id=user, user_constraints={}, top_k=10)
        prediction_map[user] = [x["spot_id"] for x in items]

    gt_map = {k: set(v) for k, v in req.ground_truth.items()}
    all_items = set(rec.spot_df["spot_id"].astype(str).tolist())
    pop_map = dict(zip(rec.feature_df["spot_id"], rec.feature_df["popularity_score"]))

    hybrid_metrics = evaluate_model("hybrid", prediction_map, gt_map, all_items, pop_map, k=10)
    baseline_pop = build_baseline_predictions(rec.feature_df, users, mode="popularity", top_k=10)
    baseline_metrics = evaluate_model("baseline_popularity", baseline_pop, gt_map, all_items, pop_map, k=10)
    return {
        "hybrid": hybrid_metrics.__dict__,
        "baseline_popularity": baseline_metrics.__dict__,
    }
