from __future__ import annotations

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
    return """
<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <title>西安旅游推荐系统 Dashboard</title>
  <style>
    body { font-family: Arial, sans-serif; margin: 24px; }
    button { margin-right: 8px; margin-top: 8px; }
    input { margin: 6px 8px 6px 0; }
    pre { background:#f5f5f5; padding:12px; border-radius:8px; white-space:pre-wrap; }
  </style>
</head>
<body>
  <h2>西安旅游推荐系统 Demo</h2>
  <p>流程：先采集数据，再构建数据管道，最后查看推荐与 AI 行程结果。</p>
  <div>
    <button onclick="collectData()">1) 采集数据</button>
    <button onclick="buildPipeline()">2) 构建管道</button>
  </div>
  <div>
    <input id="userId" placeholder="user_id" value="u1"/>
    <input id="district" placeholder="district(可选)" value="雁塔区"/>
    <button onclick="getRecommend()">3) 获取推荐</button>
    <button onclick="getPlan()">4) 生成AI行程</button>
  </div>
  <pre id="output"></pre>
  <script>
    async function collectData() {
      const res = await fetch('/collect/run', { method: 'POST' });
      const data = await res.json();
      document.getElementById('output').textContent = JSON.stringify(data, null, 2);
    }
    async function buildPipeline() {
      const res = await fetch('/pipeline/build', { method: 'POST' });
      const data = await res.json();
      document.getElementById('output').textContent = JSON.stringify(data, null, 2);
    }
    async function getRecommend() {
      const userId = document.getElementById('userId').value;
      const district = document.getElementById('district').value;
      const res = await fetch('/recommend', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({ user_id: userId, top_k: 10, district: district || null })
      });
      const data = await res.json();
      document.getElementById('output').textContent = JSON.stringify(data, null, 2);
    }
    async function getPlan() {
      const userId = document.getElementById('userId').value;
      const district = document.getElementById('district').value;
      const res = await fetch('/ai/plan', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({ user_id: userId, days: 2, budget: 1200, top_k: 8, district: district || null })
      });
      const data = await res.json();
      document.getElementById('output').textContent = JSON.stringify(data, null, 2);
    }
  </script>
</body>
</html>
"""


@app.post("/pipeline/build")
def build_pipeline() -> dict[str, Any]:
    integrator = MultiSourceIntegrator()
    export_paths = integrator.export()
    spot_df = pd.read_csv(export_paths["spots"])

    fp = FeaturePipeline()
    feature_df, tfidf = fp.build_features(spot_df)
    feature_paths = fp.save_artifacts(feature_df, tfidf)

    # MVP: 用空行为表，后续可接站内评分行为
    behavior_df = pd.DataFrame(columns=["user_id", "spot_id", "rating"])
    rec = HybridRecommender(spot_df=spot_df, feature_df=feature_df, tfidf_vectors=tfidf, behavior_df=behavior_df)

    STATE["spot_df"] = spot_df
    STATE["feature_df"] = feature_df
    STATE["tfidf"] = tfidf
    STATE["recommender"] = rec
    return {
        "message": "pipeline built",
        "spot_rows": int(len(spot_df)),
        "feature_rows": int(len(feature_df)),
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
