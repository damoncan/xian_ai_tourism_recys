from __future__ import annotations

import json
import pickle
import re
from pathlib import Path
from typing import Iterable

import jieba
import numpy as np
import pandas as pd
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from .settings import SETTINGS


DEFAULT_POSITIVE = {
    "值得",
    "好看",
    "震撼",
    "方便",
    "推荐",
    "满意",
    "漂亮",
    "热闹",
    "经典",
    "舒适",
}
DEFAULT_NEGATIVE = {
    "失望",
    "拥挤",
    "排队",
    "一般",
    "贵",
    "无聊",
    "糟糕",
    "吵",
    "坑",
    "不值",
}
DEFAULT_STOPWORDS = {"的", "了", "和", "是", "在", "就", "都", "很", "也", "而且", "以及"}


def clean_text(text: object) -> str:
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    s = str(text)
    s = re.sub(r"<[^>]+>", "", s)
    s = re.sub(r"[^\u4e00-\u9fa5a-zA-Z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip().lower()
    return s


def tokenize(text: str, stopwords: set[str] | None = None) -> list[str]:
    stop = stopwords or DEFAULT_STOPWORDS
    return [w for w in jieba.lcut(text) if w.strip() and w not in stop and len(w.strip()) > 1]


def sentiment_score(tokens: Iterable[str], positive: set[str], negative: set[str]) -> float:
    pos = 0
    neg = 0
    for token in tokens:
        if token in positive:
            pos += 1
        if token in negative:
            neg += 1
    total = pos + neg
    if total == 0:
        return 0.0
    return (pos - neg) / total


class FeaturePipeline:
    def __init__(
        self,
        max_tfidf_features: int = 2000,
        n_topics: int = 8,
        random_state: int = SETTINGS.random_seed,
    ) -> None:
        self.max_tfidf_features = max_tfidf_features
        self.n_topics = n_topics
        self.random_state = random_state
        self.tfidf_vectorizer = TfidfVectorizer(max_features=max_tfidf_features)
        self.count_vectorizer = CountVectorizer(max_features=max_tfidf_features)
        self.lda = LatentDirichletAllocation(n_components=n_topics, random_state=random_state)

    def build_features(self, spot_df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
        if spot_df.empty:
            return pd.DataFrame(), np.zeros((0, 0))

        df = spot_df.copy()
        text_col = (
            self._get_series(df, "name", "").fillna("").astype(str)
            + " "
            + self._get_series(df, "intro", "").fillna("").astype(str)
            + " "
            + self._get_series(df, "category", "").fillna("").astype(str)
            + " "
            + self._get_series(df, "tags", "").fillna("").astype(str)
        )
        df["text_clean"] = text_col.map(clean_text)
        df["tokens"] = df["text_clean"].map(lambda x: tokenize(x))
        df["tokens_joined"] = df["tokens"].map(lambda x: " ".join(x))

        tfidf_matrix = self.tfidf_vectorizer.fit_transform(df["tokens_joined"])
        count_matrix = self.count_vectorizer.fit_transform(df["tokens_joined"])
        topic_matrix = self.lda.fit_transform(count_matrix)

        df["sentiment"] = df["tokens"].map(lambda t: sentiment_score(t, DEFAULT_POSITIVE, DEFAULT_NEGATIVE))
        df["sentiment_mean"] = df["sentiment"]
        df["sentiment_var"] = 0.0
        df["negative_ratio"] = df["sentiment"].map(lambda x: max(0.0, -x))

        score_norm = self._normalize(df.get("score", pd.Series(np.nan, index=df.index)))
        heat_norm = self._normalize(df.get("heat", pd.Series(np.nan, index=df.index)))
        comment_norm = self._normalize(df.get("comment_count", pd.Series(0, index=df.index)))
        df["popularity_score"] = 0.4 * score_norm + 0.4 * heat_norm + 0.2 * comment_norm

        topic_cols = {}
        for i in range(topic_matrix.shape[1]):
            topic_cols[f"topic_{i}"] = topic_matrix[:, i]
        topic_df = pd.DataFrame(topic_cols, index=df.index)

        feature_df = pd.concat(
            [
                df[["spot_id", "name", "district", "latitude", "longitude", "sentiment_mean", "sentiment_var", "negative_ratio", "popularity_score"]],
                topic_df,
            ],
            axis=1,
        )
        return feature_df, tfidf_matrix.toarray()

    @staticmethod
    def _get_series(df: pd.DataFrame, column: str, default: object) -> pd.Series:
        if column in df.columns:
            return df[column]
        return pd.Series([default] * len(df), index=df.index)

    @staticmethod
    def _normalize(series: pd.Series) -> pd.Series:
        values = pd.to_numeric(series, errors="coerce").fillna(0.0).astype(float)
        vmin = values.min()
        vmax = values.max()
        if vmax <= vmin:
            return pd.Series(np.zeros(len(values)), index=values.index)
        return (values - vmin) / (vmax - vmin)

    def save_artifacts(
        self,
        feature_df: pd.DataFrame,
        tfidf_array: np.ndarray,
        out_dir: Path | None = None,
    ) -> dict[str, Path]:
        out = out_dir or SETTINGS.output_dir
        out.mkdir(parents=True, exist_ok=True)
        feature_path = out / "spot_features.csv"
        tfidf_path = out / "tfidf_vectors.npy"
        model_path = out / "feature_models.pkl"
        meta_path = out / "feature_meta.json"

        feature_df.to_csv(feature_path, index=False, encoding="utf-8-sig")
        np.save(tfidf_path, tfidf_array)
        with model_path.open("wb") as f:
            pickle.dump(
                {
                    "tfidf_vectorizer": self.tfidf_vectorizer,
                    "count_vectorizer": self.count_vectorizer,
                    "lda": self.lda,
                },
                f,
            )
        meta_path.write_text(
            json.dumps(
                {
                    "rows": int(len(feature_df)),
                    "topics": self.n_topics,
                    "tfidf_dim": int(tfidf_array.shape[1]) if tfidf_array.size else 0,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return {
            "features": feature_path,
            "tfidf": tfidf_path,
            "models": model_path,
            "meta": meta_path,
        }
