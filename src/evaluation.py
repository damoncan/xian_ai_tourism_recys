from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd


def precision_at_k(pred: list[str], truth: set[str], k: int) -> float:
    if k <= 0:
        return 0.0
    hit = len(set(pred[:k]) & truth)
    return hit / k


def recall_at_k(pred: list[str], truth: set[str], k: int) -> float:
    if not truth:
        return 0.0
    hit = len(set(pred[:k]) & truth)
    return hit / len(truth)


def ndcg_at_k(pred: list[str], truth: set[str], k: int) -> float:
    dcg = 0.0
    for i, item in enumerate(pred[:k], start=1):
        if item in truth:
            dcg += 1.0 / np.log2(i + 1)
    ideal_hits = min(len(truth), k)
    if ideal_hits == 0:
        return 0.0
    idcg = sum(1.0 / np.log2(i + 1) for i in range(1, ideal_hits + 1))
    return dcg / idcg


def coverage(recommendations: list[list[str]], all_items: set[str]) -> float:
    if not all_items:
        return 0.0
    rec_items = set()
    for items in recommendations:
        rec_items.update(items)
    return len(rec_items) / len(all_items)


def novelty(pred: list[str], item_popularity: dict[str, float], k: int) -> float:
    items = pred[:k]
    if not items:
        return 0.0
    pop_scores = [item_popularity.get(i, 0.0) for i in items]
    return float(np.mean([1 - s for s in pop_scores]))


@dataclass
class EvalResult:
    model: str
    precision_at_10: float
    recall_at_10: float
    ndcg_at_10: float
    coverage: float
    novelty: float


def evaluate_model(
    model_name: str,
    prediction_map: dict[str, list[str]],
    ground_truth_map: dict[str, set[str]],
    all_items: set[str],
    popularity_map: dict[str, float],
    k: int = 10,
) -> EvalResult:
    ps, rs, ns, novs = [], [], [], []
    all_recs = []
    for user, pred in prediction_map.items():
        truth = ground_truth_map.get(user, set())
        ps.append(precision_at_k(pred, truth, k))
        rs.append(recall_at_k(pred, truth, k))
        ns.append(ndcg_at_k(pred, truth, k))
        novs.append(novelty(pred, popularity_map, k))
        all_recs.append(pred[:k])
    return EvalResult(
        model=model_name,
        precision_at_10=float(np.mean(ps) if ps else 0.0),
        recall_at_10=float(np.mean(rs) if rs else 0.0),
        ndcg_at_10=float(np.mean(ns) if ns else 0.0),
        coverage=float(coverage(all_recs, all_items)),
        novelty=float(np.mean(novs) if novs else 0.0),
    )


def build_baseline_predictions(
    spot_df: pd.DataFrame,
    users: Iterable[str],
    mode: str = "popularity",
    top_k: int = 10,
) -> dict[str, list[str]]:
    df = spot_df.copy()
    if mode == "popularity":
        score_col = "popularity_score" if "popularity_score" in df.columns else "score"
        if score_col in df.columns:
            rank_source = df[score_col]
        else:
            rank_source = pd.Series([0.0] * len(df), index=df.index)
        df["_rank_score"] = pd.to_numeric(rank_source, errors="coerce").fillna(0.0)
    elif mode == "random":
        df["_rank_score"] = np.random.rand(len(df))
    else:
        raise ValueError(f"Unsupported mode: {mode}")
    top_items = df.sort_values("_rank_score", ascending=False)["spot_id"].head(top_k).astype(str).tolist()
    return {str(user): top_items for user in users}
