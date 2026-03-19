from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from .settings import SETTINGS, WORKSPACE_DIR


def _clean_text(text: object) -> str:
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    s = str(text).strip().lower()
    s = re.sub(r"<[^>]+>", "", s)
    s = re.sub(r"\s+", " ", s)
    return s


def _safe_float(value: object, default: float = np.nan) -> float:
    try:
        if value in ("", None):
            return default
        return float(str(value).replace("元", "").replace("km", "").strip())
    except (TypeError, ValueError):
        return default


def _safe_int(value: object, default: int = 0) -> int:
    try:
        if value in ("", None):
            return default
        s = re.sub(r"\D+", "", str(value))
        return int(s) if s else default
    except (TypeError, ValueError):
        return default


def _normalize_tags(raw: object) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, list):
        return [str(x).strip() for x in raw if str(x).strip()]
    s = str(raw).strip()
    if not s:
        return []
    s = s.replace("，", ",").replace("|", ",")
    parts = [x.strip() for x in s.split(",") if x.strip()]
    return sorted(set(parts))


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    if any(np.isnan(v) for v in [lat1, lon1, lat2, lon2]):
        return np.inf
    p = np.pi / 180
    a = (
        0.5
        - np.cos((lat2 - lat1) * p) / 2
        + np.cos(lat1 * p) * np.cos(lat2 * p) * (1 - np.cos((lon2 - lon1) * p)) / 2
    )
    return float(12742 * np.arcsin(np.sqrt(a)))


def _make_spot_id(name: str, district: str, lat: float, lon: float) -> str:
    key = f"{_clean_text(name)}|{_clean_text(district)}|{round(lat, 4)}|{round(lon, 4)}"
    digest = hashlib.md5(key.encode("utf-8")).hexdigest()[:12]
    return f"spot_{digest}"


class UnifiedSpot(BaseModel):
    spot_id: str
    name: str
    alias: str = ""
    city: str = "西安"
    district: str = ""
    address: str = ""
    latitude: float = Field(default=np.nan)
    longitude: float = Field(default=np.nan)
    tags: list[str] = Field(default_factory=list)
    intro: str = ""
    source: str = ""
    source_id: str = ""
    price: float = Field(default=np.nan)
    score: float = Field(default=np.nan)
    comment_count: int = 0
    heat: float = Field(default=np.nan)
    category: str = ""


class UnifiedReview(BaseModel):
    review_id: str
    spot_id: str
    user_id: str = ""
    source: str = ""
    rating: float = Field(default=np.nan)
    content: str = ""
    review_time: str = ""
    sentiment_score: float = 0.0


@dataclass
class IntegrationPaths:
    ctrip_csv: Path = SETTINGS.output_dir / "raw" / "ctrip_raw.csv"
    qunar_csv: Path = SETTINGS.output_dir / "raw" / "qunar_raw.csv"
    xian_poi_csv: Path = SETTINGS.output_dir / "raw" / "baidu_poi_raw.csv"
    recsys_tourist_csv: Path = SETTINGS.output_dir / "raw" / "recsys_tourist_raw.csv"
    ctrip_fallback_csv: Path = WORKSPACE_DIR / "携程旅行旅游景点数据分析" / "携程旅行旅游景点数据分析" / "data" / "data_pro.csv"
    qunar_fallback_csv: Path = WORKSPACE_DIR / "旅游推荐系统" / "016-旅游推荐系统" / "spider" / "spider" / "newtempData.csv"
    xian_poi_fallback_csv: Path = WORKSPACE_DIR / "Django_pyecharts_scrapy-main" / "xian_poi" / "数据处理" / "warehouse_xian_poi.csv"


class MultiSourceIntegrator:
    def __init__(self, paths: IntegrationPaths | None = None) -> None:
        self.paths = paths or IntegrationPaths()

    def load_sources(self) -> list[pd.DataFrame]:
        ctrip_path = self.paths.ctrip_csv if self.paths.ctrip_csv.exists() else self.paths.ctrip_fallback_csv
        qunar_path = self.paths.qunar_csv if self.paths.qunar_csv.exists() else self.paths.qunar_fallback_csv
        poi_path = self.paths.xian_poi_csv if self.paths.xian_poi_csv.exists() else self.paths.xian_poi_fallback_csv
        return [
            self._load_ctrip(ctrip_path),
            self._load_qunar(qunar_path),
            self._load_xian_poi(poi_path),
            self._load_recsys_tourist(self.paths.recsys_tourist_csv),
        ]

    def _load_ctrip(self, path: Path) -> pd.DataFrame:
        if not path.exists():
            return pd.DataFrame()
        df = pd.read_csv(path)
        keep = pd.DataFrame(
            {
                "name": df.get("poiName", ""),
                "district": df.get("districtName", ""),
                "address": df.get("districtName", ""),
                "latitude": pd.to_numeric(df.get("latitude", np.nan), errors="coerce"),
                "longitude": pd.to_numeric(df.get("longitude", np.nan), errors="coerce"),
                "tags": df.get("tagNameList", ""),
                "intro": df.get("preferentialDesc", ""),
                "source": "ctrip",
                "source_id": df.get("poiId", "").astype(str) if "poiId" in df else "",
                "price": pd.to_numeric(df.get("price", np.nan), errors="coerce"),
                "score": pd.to_numeric(df.get("commentScore", np.nan), errors="coerce"),
                "comment_count": pd.to_numeric(df.get("commentCount", 0), errors="coerce").fillna(0).astype(int),
                "heat": pd.to_numeric(df.get("heatScore", np.nan), errors="coerce"),
                "category": df.get("zoneName", ""),
            }
        )
        return keep

    def _load_qunar(self, path: Path) -> pd.DataFrame:
        if not path.exists():
            return pd.DataFrame()
        df = pd.read_csv(path)
        keep = pd.DataFrame(
            {
                "name": df.get("title", ""),
                "district": df.get("province", ""),
                "address": df.get("detailAddress", ""),
                "latitude": np.nan,
                "longitude": np.nan,
                "tags": df.get("level", ""),
                "intro": df.get("detailIntro", ""),
                "source": "qunar",
                "source_id": df.index.astype(str),
                "price": pd.to_numeric(df.get("price", np.nan), errors="coerce"),
                "score": pd.to_numeric(df.get("score", np.nan), errors="coerce"),
                "comment_count": pd.to_numeric(df.get("commentsLen", 0), errors="coerce").fillna(0).astype(int),
                "heat": pd.to_numeric(df.get("star", np.nan), errors="coerce"),
                "category": df.get("level", ""),
            }
        )
        return keep

    def _load_xian_poi(self, path: Path) -> pd.DataFrame:
        if not path.exists():
            return pd.DataFrame()
        df = pd.read_csv(path)
        keep = pd.DataFrame(
            {
                "name": df.get("name", ""),
                "district": df.get("district", ""),
                "address": df.get("address", ""),
                "latitude": pd.to_numeric(df.get("lat", np.nan), errors="coerce"),
                "longitude": pd.to_numeric(df.get("lng", np.nan), errors="coerce"),
                "tags": df.get("tag", ""),
                "intro": df.get("detail", ""),
                "source": "baidu_poi",
                "source_id": df.get("uid", "").astype(str) if "uid" in df else "",
                "price": np.nan,
                "score": pd.to_numeric(df.get("overall_rating", np.nan), errors="coerce"),
                "comment_count": pd.to_numeric(df.get("comment_num", 0), errors="coerce").fillna(0).astype(int),
                "heat": pd.to_numeric(df.get("overall_rating", np.nan), errors="coerce"),
                "category": df.get("poi_category", ""),
            }
        )
        return keep

    def _load_recsys_tourist(self, path: Path) -> pd.DataFrame:
        if not path.exists():
            return pd.DataFrame()
        df = pd.read_csv(path)
        keep = pd.DataFrame(
            {
                "name": df.get("title", ""),
                "district": "西安",
                "address": df.get("address", ""),
                "latitude": np.nan,
                "longitude": np.nan,
                "tags": df.get("level", ""),
                "intro": df.get("intro", ""),
                "source": "rec_sys",
                "source_id": df.get("id", "").astype(str) if "id" in df else df.index.astype(str),
                "price": pd.to_numeric(df.get("price", np.nan), errors="coerce"),
                "score": np.nan,
                "comment_count": pd.to_numeric(df.get("rate_num", 0), errors="coerce").fillna(0).astype(int),
                "heat": pd.to_numeric(df.get("sump", np.nan), errors="coerce"),
                "category": df.get("level", ""),
            }
        )
        return keep

    def build_unified_spot_table(self, dfs: Iterable[pd.DataFrame]) -> pd.DataFrame:
        frames = [df for df in dfs if not df.empty]
        if not frames:
            return pd.DataFrame(columns=UnifiedSpot.model_fields.keys())
        raw = pd.concat(frames, ignore_index=True)
        raw["name_norm"] = raw["name"].map(_clean_text)
        raw["address_norm"] = raw["address"].map(_clean_text)
        raw["district_norm"] = raw["district"].map(_clean_text)
        raw = raw[raw["name_norm"] != ""].copy()

        merged_rows: list[dict] = []
        for row in raw.to_dict(orient="records"):
            matched_idx = self._match_existing(row, merged_rows)
            if matched_idx is None:
                lat = _safe_float(row.get("latitude"))
                lon = _safe_float(row.get("longitude"))
                spot_id = _make_spot_id(row.get("name", ""), row.get("district", ""), lat, lon)
                spot = UnifiedSpot(
                    spot_id=spot_id,
                    name=str(row.get("name", "")),
                    district=str(row.get("district", "")),
                    address=str(row.get("address", "")),
                    latitude=lat,
                    longitude=lon,
                    tags=_normalize_tags(row.get("tags")),
                    intro=str(row.get("intro", "")),
                    source=str(row.get("source", "")),
                    source_id=str(row.get("source_id", "")),
                    price=_safe_float(row.get("price")),
                    score=_safe_float(row.get("score")),
                    comment_count=_safe_int(row.get("comment_count")),
                    heat=_safe_float(row.get("heat")),
                    category=str(row.get("category", "")),
                )
                merged_rows.append(spot.model_dump())
                continue

            self._merge_into(merged_rows[matched_idx], row)

        result = pd.DataFrame(merged_rows)
        return result

    def _match_existing(self, row: dict, merged_rows: list[dict]) -> int | None:
        row_source_id = str(row.get("source_id", "")).strip()
        row_source = str(row.get("source", "")).strip()
        row_name = _clean_text(row.get("name", ""))
        row_address = _clean_text(row.get("address", ""))
        row_lat = _safe_float(row.get("latitude"))
        row_lon = _safe_float(row.get("longitude"))
        for i, spot in enumerate(merged_rows):
            if row_source and row_source_id and spot["source"] == row_source and spot["source_id"] == row_source_id:
                return i
            if _clean_text(spot["name"]) == row_name and _clean_text(spot["address"]) == row_address and row_address:
                return i
            if _clean_text(spot["name"]) == row_name:
                dist = _haversine_km(
                    _safe_float(spot["latitude"]),
                    _safe_float(spot["longitude"]),
                    row_lat,
                    row_lon,
                )
                if dist <= 0.5:
                    return i
        return None

    def _merge_into(self, base: dict, incoming: dict) -> None:
        base["tags"] = sorted(set(base.get("tags", []) + _normalize_tags(incoming.get("tags"))))
        for key in ["intro", "category", "address", "district"]:
            if len(str(incoming.get(key, ""))) > len(str(base.get(key, ""))):
                base[key] = str(incoming.get(key, ""))
        for key in ["price", "score", "heat"]:
            in_num = _safe_float(incoming.get(key))
            base_num = _safe_float(base.get(key))
            if np.isnan(base_num) and not np.isnan(in_num):
                base[key] = in_num
        base["comment_count"] = max(_safe_int(base.get("comment_count")), _safe_int(incoming.get("comment_count")))

    def export(self, out_dir: Path | None = None) -> dict[str, Path]:
        out = out_dir or SETTINGS.output_dir
        out.mkdir(parents=True, exist_ok=True)
        sources = self.load_sources()
        spots = self.build_unified_spot_table(sources)
        spots_path = out / "spot_unified.csv"
        spots.to_csv(spots_path, index=False, encoding="utf-8-sig")

        metadata = {
            "rows": int(len(spots)),
            "sources_loaded": sum(0 if df.empty else 1 for df in sources),
            "columns": list(spots.columns),
        }
        meta_path = out / "spot_unified_meta.json"
        meta_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"spots": spots_path, "meta": meta_path}


if __name__ == "__main__":
    integrator = MultiSourceIntegrator()
    paths = integrator.export()
    print("Unified dataset exported:")
    for k, v in paths.items():
        print(f"- {k}: {v}")
