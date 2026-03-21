from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class RankWeights:
    content: float = 0.28
    cf: float = 0.24
    sentiment: float = 0.18
    geo: float = 0.15
    popularity: float = 0.10
    novelty: float = 0.05


class HybridRecommender:
    def __init__(
        self,
        spot_df: pd.DataFrame,
        feature_df: pd.DataFrame,
        tfidf_vectors: np.ndarray,
        behavior_df: pd.DataFrame | None = None,
    ) -> None:
        self.spot_df = spot_df.copy()
        self.feature_df = feature_df.copy()
        self.tfidf_vectors = tfidf_vectors
        self.behavior_df = behavior_df.copy() if behavior_df is not None else pd.DataFrame(columns=["user_id", "spot_id", "rating"])
        self._spot_index = {spot_id: i for i, spot_id in enumerate(self.spot_df["spot_id"].tolist())}

    def recommend(
        self,
        user_id: str,
        user_constraints: dict[str, Any] | None = None,
        top_k: int = 10,
        weights: RankWeights | None = None,
    ) -> list[dict[str, Any]]:
        if self.spot_df.empty:
            return []
        weights = weights or RankWeights()
        user_constraints = user_constraints or {}
        consumed = self._get_user_consumed_set(user_id)

        content_scores = self._content_recall_scores(user_id, consumed)
        cf_scores = self._cf_recall_scores(user_id, consumed)
        novelty_scores = self._novelty_scores()
        geo_scores = self._geo_scores(user_constraints)

        all_rows = []
        for _, row in self.spot_df.iterrows():
            spot_id = row["spot_id"]
            if spot_id in consumed:
                continue
            feature_row = self.feature_df[self.feature_df["spot_id"] == spot_id]
            sent_score = float(feature_row["sentiment_mean"].iloc[0]) if not feature_row.empty else 0.0
            pop_score = float(feature_row["popularity_score"].iloc[0]) if not feature_row.empty else 0.0
            final_score = (
                weights.content * content_scores.get(spot_id, 0.0)
                + weights.cf * cf_scores.get(spot_id, 0.0)
                + weights.sentiment * self._normalize_sentiment(sent_score)
                + weights.geo * geo_scores.get(spot_id, 0.0)
                + weights.popularity * pop_score
                + weights.novelty * novelty_scores.get(spot_id, 0.0)
            )
            all_rows.append(
                {
                    "spot_id": spot_id,
                    "name": row.get("name", ""),
                    "district": row.get("district", ""),
                    "final_score": final_score,
                    "content_score": content_scores.get(spot_id, 0.0),
                    "cf_score": cf_scores.get(spot_id, 0.0),
                    "sentiment_score": self._normalize_sentiment(sent_score),
                    "geo_score": geo_scores.get(spot_id, 0.0),
                    "popularity_score": pop_score,
                    "novelty_score": novelty_scores.get(spot_id, 0.0),
                    "explanations": self._build_explanations(spot_id, row, content_scores, cf_scores, sent_score, geo_scores),
                }
            )

        ranked = sorted(all_rows, key=lambda x: x["final_score"], reverse=True)
        return ranked[:top_k]

    def _get_user_consumed_set(self, user_id: str) -> set[str]:
        if self.behavior_df.empty:
            return set()
        user_rows = self.behavior_df[self.behavior_df["user_id"].astype(str) == str(user_id)]
        return set(user_rows["spot_id"].astype(str).tolist())

    def _content_recall_scores(self, user_id: str, consumed: set[str]) -> dict[str, float]:
        if self.tfidf_vectors.size == 0:
            return {}
        if not consumed:
            avg_sim = cosine_similarity(self.tfidf_vectors).mean(axis=0)
            return {sid: float(avg_sim[idx]) for sid, idx in self._spot_index.items()}
        consumed_idx = [self._spot_index[sid] for sid in consumed if sid in self._spot_index]
        if not consumed_idx:
            return {}
        user_profile = self.tfidf_vectors[consumed_idx].mean(axis=0, keepdims=True)
        sim = cosine_similarity(user_profile, self.tfidf_vectors)[0]
        return {sid: float(sim[idx]) for sid, idx in self._spot_index.items()}

    def _cf_recall_scores(self, user_id: str, consumed: set[str]) -> dict[str, float]:
        if self.behavior_df.empty:
            return {}
        matrix = self.behavior_df.copy()
        matrix["rating"] = pd.to_numeric(matrix["rating"], errors="coerce").fillna(1.0)
        pivot = matrix.pivot_table(index="user_id", columns="spot_id", values="rating", fill_value=0.0)
        if str(user_id) not in pivot.index:
            return {}
        sim = cosine_similarity(pivot.values)
        user_idx = list(pivot.index).index(str(user_id))
        sim_scores = sim[user_idx]
        weighted = np.dot(sim_scores, pivot.values)
        weighted_series = pd.Series(weighted, index=pivot.columns).astype(float)
        weighted_series.loc[list(consumed & set(weighted_series.index))] = 0.0
        if weighted_series.max() > 0:
            weighted_series = weighted_series / weighted_series.max()
        return weighted_series.to_dict()

    def _geo_scores(self, user_constraints: dict[str, Any]) -> dict[str, float]:
        lat = user_constraints.get("lat")
        lon = user_constraints.get("lon")
        district_pref = user_constraints.get("district")
        if lat is None or lon is None:
            base = pd.Series(0.5, index=self.spot_df.index)
        else:
            lat_series = pd.to_numeric(self.spot_df["latitude"], errors="coerce")
            lon_series = pd.to_numeric(self.spot_df["longitude"], errors="coerce")
            dist = np.sqrt((lat_series - float(lat)) ** 2 + (lon_series - float(lon)) ** 2)
            base = 1 - self._normalize_series(dist.fillna(dist.max()))
        if district_pref:
            district_match = (self.spot_df["district"].astype(str) == str(district_pref)).astype(float)
            base = 0.7 * base + 0.3 * district_match
        return {row["spot_id"]: float(base.iloc[i]) for i, row in self.spot_df.reset_index(drop=True).iterrows()}

    def _novelty_scores(self) -> dict[str, float]:
        if "popularity_score" in self.feature_df.columns:
            popularity_raw = self.feature_df["popularity_score"]
        else:
            popularity_raw = pd.Series([0.0] * len(self.feature_df), index=self.feature_df.index)
        pop = pd.to_numeric(popularity_raw, errors="coerce").fillna(0.0)
        novelty = 1 - self._normalize_series(pop)
        return {self.feature_df.iloc[i]["spot_id"]: float(novelty.iloc[i]) for i in range(len(self.feature_df))}

    @staticmethod
    def _normalize_series(series: pd.Series) -> pd.Series:
        if series.max() <= series.min():
            return pd.Series(np.zeros(len(series)), index=series.index)
        return (series - series.min()) / (series.max() - series.min())

    @staticmethod
    def _normalize_sentiment(sentiment: float) -> float:
        return max(0.0, min(1.0, (sentiment + 1) / 2))

    def _build_explanations(
        self,
        spot_id: str,
        row: pd.Series,
        content_scores: dict[str, float],
        cf_scores: dict[str, float],
        sentiment: float,
        geo_scores: dict[str, float],
    ) -> dict[str, str]:
        return {
            "reason_content": f"内容相似度 {content_scores.get(spot_id, 0.0):.3f}，匹配标签/主题偏好。",
            "reason_sentiment": f"评论情感得分 {sentiment:.3f}，口碑稳定性较好。",
            "reason_behavior": f"协同过滤得分 {cf_scores.get(spot_id, 0.0):.3f}，相似用户有正反馈。",
            "reason_geo": f"地理可达性得分 {geo_scores.get(spot_id, 0.0):.3f}，结合西安区域偏好。",
            "reason_profile": f"综合推荐 {row.get('name', '')}（{row.get('district', '未知区域')}）",
        }
