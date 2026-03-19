from __future__ import annotations

import csv
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import pymysql
import requests

from ..settings import SETTINGS


@dataclass
class CollectorConfig:
    output_dir: Path = SETTINGS.output_dir / "raw"
    timeout_seconds: int = 25
    ctrip_pages: int = 10
    qunar_pages: int = 8
    baidu_pages: int = 8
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
        results["qunar"] = self.collect_qunar()
        baidu = self.collect_baidu_poi()
        if baidu is not None:
            results["baidu_poi"] = baidu
        recsys = self.collect_recsys_mysql()
        if recsys:
            results.update(recsys)
        return results

    def collect_ctrip(self) -> Path:
        url = "https://m.ctrip.com/restapi/soa2/18109/json/getAttractionList"
        params = {"_fxpcqlniredt": "xian-rec", "x-traceID": "xian-rec-trace"}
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
            "districtId": 100063,  # 陕西
            "sortType": 1,
            "count": 10,
            "filter": {"filterItems": ["0"]},
            "returnModuleType": "product",
        }
        rows: list[dict[str, Any]] = []
        for page in range(1, self.cfg.ctrip_pages + 1):
            body = dict(payload_head)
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
                        "sf": self.cfg.province_name,
                    }
                )
        out = self.cfg.output_dir / "ctrip_raw.csv"
        pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
        return out

    def collect_qunar(self) -> Path:
        list_url = "https://piao.qunar.com/ticket/list.json?keyword={city}&page={page}"
        rows: list[dict[str, Any]] = []
        for page in range(1, self.cfg.qunar_pages + 1):
            try:
                resp = self.session.get(
                    list_url.format(city=self.cfg.target_city, page=page),
                    timeout=self.cfg.timeout_seconds,
                )
                resp.raise_for_status()
                data = resp.json()
            except Exception:
                continue
            for item in data.get("data", {}).get("sightList", []):
                rows.append(
                    {
                        "title": item.get("sightName", ""),
                        "level": item.get("star", ""),
                        "province": self.cfg.province_name,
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
        out = self.cfg.output_dir / "qunar_raw.csv"
        pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
        return out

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
