from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pymysql
import requests

from ..settings import SETTINGS


@dataclass
class CollectorConfig:
    output_dir: Path = SETTINGS.output_dir / "raw"
    timeout_seconds: int = int(os.getenv("COLLECT_TIMEOUT_SECONDS", "25"))
    ctrip_pages: int = int(os.getenv("COLLECT_CTRIP_PAGES", "30"))
    qunar_pages: int = int(os.getenv("COLLECT_QUNAR_PAGES", "20"))
    baidu_pages: int = int(os.getenv("COLLECT_BAIDU_PAGES", "20"))
    collect_scope: str = os.getenv("COLLECT_SCOPE", "xian").strip().lower()  # xian | nationwide
    target_city: str = "西安"
    target_region: str = "西安市"
    province_name: str = "陕西"


class CollectorManager:
    def __init__(self, config: CollectorConfig | None = None) -> None:
        self.cfg = config or CollectorConfig()
        self.cfg.output_dir.mkdir(parents=True, exist_ok=True)
        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
                )
            }
        )

    def run_all(self) -> dict[str, Path]:
        results: dict[str, Path] = {}
        results["ctrip"] = self.collect_ctrip()
        qunar_spot, qunar_review = self.collect_qunar()
        results["qunar"] = qunar_spot
        if qunar_review is not None:
            results["qunar_review"] = qunar_review
        baidu = self.collect_baidu_poi()
        if baidu is not None:
            results["baidu_poi"] = baidu
        recsys = self.collect_recsys_mysql()
        if recsys:
            results.update(recsys)
        rating_path = self.build_user_item_rating()
        if rating_path is not None:
            results["user_item_rating"] = rating_path
        return results

    def collect_ctrip(self) -> Path:
        url = "https://m.ctrip.com/restapi/soa2/18109/json/getAttractionList"
        params = {"_fxpcqlniredt": "xian-rec", "x-traceID": "xian-rec-trace"}
        district_map = {"陕西": 100063}
        if self.cfg.collect_scope == "nationwide":
            district_map = {
                "北京": 1, "上海": 2, "广东": 100051, "新疆": 100008, "江西": 100054,
                "云南": 100007, "浙江": 100065, "湖南": 100053, "湖北": 100067,
                "广西": 100052, "四川": 100009, "贵州": 100064, "辽宁": 100061,
                "江苏": 100066, "山东": 100001, "福建": 100055, "河南": 100002,
                "河北": 100003, "山西": 100004, "安徽": 100056, "天津": 3,
                "重庆": 4, "海南": 100060, "甘肃": 100010, "宁夏": 100011,
                "青海": 100012, "西藏": 100013, "内蒙古": 100014, "吉林": 100015,
                "黑龙江": 100016,
            }
        payload_head = {
            "head": {
                "cid": "xian-rec",
                "ctok": "",
                "cver": "1.0",
                "lang": "01",
                "sid": "8888",
                "syscode": "09",
                "auth": "",
                "xsid": "",
                "extension": [],
            },
            "scene": "online",
            "districtId": 100063,
            "sortType": 1,
            "count": 10,
            "filter": {"filterItems": ["0"]},
            "returnModuleType": "product",
        }
        rows: list[dict[str, Any]] = []
        for province, district_id in district_map.items():
            for page in range(1, self.cfg.ctrip_pages + 1):
                body = dict(payload_head)
                body["districtId"] = district_id
                body["index"] = page
                try:
                    resp = self.session.post(url, params=params, json=body, timeout=self.cfg.timeout_seconds)
                    resp.raise_for_status()
                    data = resp.json()
                except Exception:
                    continue
                for feed in data.get("attractionList", []):
                    card = feed.get("card", {})
                    coordinate = card.get("coordinate", {})
                    rows.append(
                        {
                            "poiId": card.get("poiId", ""),
                            "zoneName": card.get("zoneName", ""),
                            "poiName": card.get("poiName", ""),
                            "commentCount": card.get("commentCount", ""),
                            "commentScore": card.get("commentScore", ""),
                            "districtName": card.get("districtName", ""),
                            "coverImageUrl": card.get("coverImageUrl", ""),
                            "distanceStr": card.get("distanceStr", ""),
                            "tagNameList": json.dumps(card.get("tagNameList", []), ensure_ascii=False),
                            "detailUrl": card.get("detailUrl", ""),
                            "preferentialDesc": card.get("preferentialDesc", ""),
                            "price": card.get("price", ""),
                            "latitude": coordinate.get("latitude", ""),
                            "longitude": coordinate.get("longitude", ""),
                            "heatScore": card.get("heatScore", ""),
                            "sf": province,
                        }
                    )
        out = self.cfg.output_dir / "ctrip_raw.csv"
        pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
        return out

    def collect_qunar(self) -> tuple[Path, Path | None]:
        list_url = "https://piao.qunar.com/ticket/list.json?keyword={city}&page={page}"
        comment_url = (
            "https://piao.qunar.com/ticket/detailLight/sightCommentList.json"
            "?sightId={sight_id}&pageSize=10&index=1"
        )
        rows: list[dict[str, Any]] = []
        review_rows: list[dict[str, Any]] = []
        cities = [self.cfg.target_city]
        if self.cfg.collect_scope == "nationwide":
            cities = [
                "北京", "上海", "广州", "深圳", "杭州", "南京", "苏州", "成都", "重庆", "武汉",
                "西安", "长沙", "青岛", "厦门", "昆明", "三亚", "大理", "丽江", "拉萨", "哈尔滨",
                "长春", "沈阳", "郑州", "济南", "福州", "南昌", "贵阳", "桂林", "乌鲁木齐", "呼和浩特",
            ]
        for city in cities:
            for page in range(1, self.cfg.qunar_pages + 1):
                try:
                    resp = self.session.get(
                        list_url.format(city=city, page=page),
                        timeout=self.cfg.timeout_seconds,
                    )
                    resp.raise_for_status()
                    data = resp.json()
                except Exception:
                    continue
                for item in data.get("data", {}).get("sightList", []):
                    sight_id = str(item.get("sightId", "")).strip()
                    rows.append(
                        {
                            "sightId": sight_id,
                            "title": item.get("sightName", ""),
                            "level": item.get("star", ""),
                            "province": city,
                            "star": item.get("star", ""),
                            "detailAddress": item.get("address", ""),
                            "shortIntro": item.get("intro", ""),
                            "detailUrl": f"https://piao.qunar.com/ticket/detail_{item.get('sightId', '')}.html",
                            "score": item.get("score", ""),
                            "price": item.get("qunarPrice", ""),
                            "commentsTotal": item.get("commentCount", ""),
                            "detailIntro": item.get("intro", ""),
                            "img_list": json.dumps([item.get("sightImgURL", "")], ensure_ascii=False),
                            "comments": "[]",
                            "cover": item.get("sightImgURL", ""),
                            "discount": item.get("discount", ""),
                            "saleCount": item.get("saleCount", ""),
                        }
                    )
                    if not sight_id:
                        continue
                    c_data = self._fetch_qunar_comment_json(sight_id)
                    if c_data is None:
                        continue
                    for c in c_data.get("data", {}).get("commentList", []):
                        content = str(c.get("content", "")).strip()
                        if not content or content == "用户未点评，系统默认好评。":
                            continue
                        author = str(c.get("author", "")).strip() or "anonymous"
                        review_rows.append(
                            {
                                "source": "qunar",
                                "source_id": sight_id,
                                "user_id": self._normalize_user_id("qunar", author),
                                "user_name": author,
                                "rating": c.get("score", ""),
                                "rating_time": c.get("date", ""),
                                "content": content,
                            }
                        )
        out = self.cfg.output_dir / "qunar_raw.csv"
        pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
        review_out = self.cfg.output_dir / "qunar_review_raw.csv"
        if review_rows:
            pd.DataFrame(review_rows).to_csv(review_out, index=False, encoding="utf-8-sig")
            return out, review_out
        return out, None

    def _fetch_qunar_comment_json(self, sight_id: str) -> dict[str, Any] | None:
        comment_url = (
            "https://piao.qunar.com/ticket/detailLight/sightCommentList.json"
            "?sightId={sight_id}&pageSize=10&index=1"
        )
        # First attempt: use sightId directly from list API.
        try:
            resp = self.session.get(
                comment_url.format(sight_id=sight_id),
                timeout=self.cfg.timeout_seconds,
            )
            resp.raise_for_status()
            data = resp.json()
            if data.get("data", {}).get("commentList"):
                return data
        except Exception:
            pass

        # Second attempt: resolve comment sight id from detail page.
        try:
            detail_url = f"https://piao.qunar.com/ticket/detail_{sight_id}.html"
            html_resp = self.session.get(detail_url, timeout=self.cfg.timeout_seconds)
            html_resp.raise_for_status()
            html = html_resp.text
            match = re.search(r'data-sightid="(\d+)"', html)
            if not match:
                return None
            comment_sight_id = match.group(1)
            resp = self.session.get(
                comment_url.format(sight_id=comment_sight_id),
                timeout=self.cfg.timeout_seconds,
            )
            resp.raise_for_status()
            data = resp.json()
            if data.get("data", {}).get("commentList"):
                return data
        except Exception:
            return None
        return None

    def collect_baidu_poi(self) -> Path | None:
        ak = os.getenv("BAIDU_MAP_AK", "").strip()
        if not ak:
            return None
        url = "https://api.map.baidu.com/place/v2/search"
        queries = ["景点", "文物古迹", "博物馆", "公园", "风景区", "寺庙"]
        rows: list[dict[str, Any]] = []
        for query in queries:
            for page in range(self.cfg.baidu_pages):
                params = {
                    "query": query,
                    "region": self.cfg.target_region,
                    "output": "json",
                    "ak": ak,
                    "page_size": 20,
                    "scope": 2,
                    "page_num": page,
                }
                try:
                    resp = self.session.get(url, params=params, timeout=self.cfg.timeout_seconds)
                    resp.raise_for_status()
                    data = resp.json()
                except Exception:
                    continue
                if data.get("status") != 0:
                    continue
                for poi in data.get("results", []):
                    loc = poi.get("location", {})
                    detail = poi.get("detail_info", {})
                    rows.append(
                        {
                            "name": poi.get("name", ""),
                            "lng": loc.get("lng", ""),
                            "lat": loc.get("lat", ""),
                            "address": poi.get("address", ""),
                            "city": poi.get("city", ""),
                            "area": poi.get("area", ""),
                            "uid": poi.get("uid", ""),
                            "tag": detail.get("tag", ""),
                            "overall_rating": detail.get("overall_rating", ""),
                            "comment_num": detail.get("comment_num", ""),
                            "poi_category": query,
                        }
                    )
        out = self.cfg.output_dir / "baidu_poi_raw.csv"
        pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
        return out

    def collect_recsys_mysql(self) -> dict[str, Path]:
        host = os.getenv("RECSYS_DB_HOST", "").strip()
        user = os.getenv("RECSYS_DB_USER", "").strip()
        password = os.getenv("RECSYS_DB_PASSWORD", "").strip()
        database = os.getenv("RECSYS_DB_NAME", "db_tourist_recommend").strip()
        if not host or not user:
            return {}
        port = int(os.getenv("RECSYS_DB_PORT", "3306"))
        try:
            conn = pymysql.connect(
                host=host,
                port=port,
                user=user,
                password=password,
                database=database,
                charset="utf8mb4",
            )
        except Exception:
            return {}
        out: dict[str, Path] = {}
        try:
            tourist_df = pd.read_sql(
                "SELECT id,title,price,address,intro,sump,rate_num,level FROM user_tourist",
                conn,
            )
            rate_df = pd.read_sql(
                "SELECT user_id,tourist_id,mark,create_time FROM user_rate",
                conn,
            )
            tourist_out = self.cfg.output_dir / "recsys_tourist_raw.csv"
            rate_out = self.cfg.output_dir / "recsys_rate_raw.csv"
            tourist_df.to_csv(tourist_out, index=False, encoding="utf-8-sig")
            rate_df.to_csv(rate_out, index=False, encoding="utf-8-sig")
            out["recsys_tourist"] = tourist_out
            out["recsys_rate"] = rate_out
        finally:
            conn.close()
        return out

    def build_user_item_rating(self) -> Path | None:
        parts: list[pd.DataFrame] = []
        qunar_review_path = self.cfg.output_dir / "qunar_review_raw.csv"
        if qunar_review_path.exists():
            qdf = pd.read_csv(qunar_review_path)
            qdf = pd.DataFrame(
                {
                    "user_id": qdf.get("user_id", ""),
                    "source": qdf.get("source", "qunar"),
                    "source_id": qdf.get("source_id", "").astype(str),
                    "rating": pd.to_numeric(qdf.get("rating", np.nan), errors="coerce"),
                    "rating_time": qdf.get("rating_time", ""),
                    "content": qdf.get("content", ""),
                }
            )
            parts.append(qdf)

        recsys_rate_path = self.cfg.output_dir / "recsys_rate_raw.csv"
        if recsys_rate_path.exists():
            rdf = pd.read_csv(recsys_rate_path)
            rdf = pd.DataFrame(
                {
                    "user_id": rdf.get("user_id", "").map(lambda x: self._normalize_user_id("rec_sys", str(x))),
                    "source": "rec_sys",
                    "source_id": rdf.get("tourist_id", "").astype(str),
                    "rating": pd.to_numeric(rdf.get("mark", np.nan), errors="coerce"),
                    "rating_time": rdf.get("create_time", ""),
                    "content": "",
                }
            )
            parts.append(rdf)

        ctrip_path = self.cfg.output_dir / "ctrip_raw.csv"
        if ctrip_path.exists():
            cdf = pd.read_csv(ctrip_path)
            c_rows: list[dict[str, Any]] = []
            for _, row in cdf.iterrows():
                source_id = str(row.get("poiId", "")).strip()
                if not source_id:
                    continue
                rating = self._safe_float(row.get("commentScore"))
                count = self._safe_int(row.get("commentCount"))
                if np.isnan(rating) or rating <= 0:
                    continue
                # Use capped virtual users derived from real website aggregate signals.
                sample_n = max(1, min(count, 5))
                for i in range(sample_n):
                    c_rows.append(
                        {
                            "user_id": f"ctrip_agg_{source_id}_{i+1}",
                            "source": "ctrip",
                            "source_id": source_id,
                            "rating": float(min(5.0, max(0.0, rating))),
                            "rating_time": "",
                            "content": "",
                        }
                    )
            if c_rows:
                parts.append(pd.DataFrame(c_rows))

        if not parts:
            return None

        merged = pd.concat(parts, ignore_index=True)
        merged = merged.dropna(subset=["source_id", "rating"])
        merged["source_id"] = merged["source_id"].astype(str).str.strip()
        merged = merged[merged["source_id"] != ""]
        merged["rating"] = merged["rating"].clip(lower=0, upper=5)
        merged = merged.drop_duplicates(subset=["user_id", "source", "source_id", "rating_time"])

        out = self.cfg.output_dir / "user_item_rating_raw.csv"
        merged.to_csv(out, index=False, encoding="utf-8-sig")
        return out

    @staticmethod
    def _normalize_user_id(source: str, raw_user: str) -> str:
        user = re.sub(r"\s+", "_", raw_user.strip())
        return f"{source}_{user[:60]}"

    @staticmethod
    def _safe_float(value: object) -> float:
        try:
            if value in ("", None):
                return np.nan
            return float(value)
        except Exception:
            return np.nan

    @staticmethod
    def _safe_int(value: object) -> int:
        try:
            if value in ("", None):
                return 0
            s = re.sub(r"\D+", "", str(value))
            return int(s) if s else 0
        except Exception:
            return 0
