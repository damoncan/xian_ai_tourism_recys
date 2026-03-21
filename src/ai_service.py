from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, Field

from .settings import SETTINGS

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover
    OpenAI = None


class DayPlan(BaseModel):
    day: int
    morning: str
    afternoon: str
    evening: str
    estimated_cost: float = 0.0


class AIPlanResponse(BaseModel):
    summary: str
    explanations: list[dict[str, str]] = Field(default_factory=list)
    itinerary: list[DayPlan] = Field(default_factory=list)
    alternatives: list[str] = Field(default_factory=list)
    risk_tips: list[str] = Field(default_factory=list)


class AITravelPlanner:
    def __init__(self) -> None:
        self.client = None
        if OpenAI and SETTINGS.llm_api_key:
            self.client = OpenAI(api_key=SETTINGS.llm_api_key, base_url=SETTINGS.llm_base_url)

    def explain_and_plan(
        self,
        recommendations: list[dict[str, Any]],
        constraints: dict[str, Any] | None = None,
    ) -> AIPlanResponse:
        constraints = constraints or {}
        if self.client is None:
            return self._fallback_plan(recommendations, constraints)
        try:
            return self._llm_plan(recommendations, constraints)
        except Exception:
            return self._fallback_plan(recommendations, constraints)

    def _llm_plan(self, recommendations: list[dict[str, Any]], constraints: dict[str, Any]) -> AIPlanResponse:
        prompt = self._build_prompt(recommendations, constraints)
        completion = self.client.chat.completions.create(
            model=SETTINGS.llm_model,
            messages=[
                {"role": "system", "content": "你是旅游推荐解释与行程规划助手，只能基于输入证据输出 JSON。"},
                {"role": "user", "content": prompt},
            ],
            temperature=0.4,
            response_format={"type": "json_object"},
        )
        content = completion.choices[0].message.content or "{}"
        data = json.loads(content)
        return AIPlanResponse(**data)

    def _build_prompt(self, recommendations: list[dict[str, Any]], constraints: dict[str, Any]) -> str:
        schema_hint = {
            "summary": "string",
            "explanations": [{"spot_name": "string", "reason": "string"}],
            "itinerary": [{"day": 1, "morning": "string", "afternoon": "string", "evening": "string", "estimated_cost": 0}],
            "alternatives": ["string"],
            "risk_tips": ["string"],
        }
        return (
            "请根据以下推荐结果和用户约束，输出严格 JSON，不要输出多余文本。\n"
            f"用户约束: {json.dumps(constraints, ensure_ascii=False)}\n"
            f"推荐列表: {json.dumps(recommendations, ensure_ascii=False)}\n"
            f"输出格式: {json.dumps(schema_hint, ensure_ascii=False)}"
        )

    def _fallback_plan(self, recommendations: list[dict[str, Any]], constraints: dict[str, Any]) -> AIPlanResponse:
        days = max(1, int(constraints.get("days", 2)))
        budget = float(constraints.get("budget", 1200))
        picks = recommendations[: days * 2]
        explanations = [
            {"spot_name": x.get("name", ""), "reason": x.get("explanations", {}).get("reason_content", "综合匹配较高")}
            for x in picks
        ]

        itinerary: list[DayPlan] = []

        def _pick_name(idx: int, fallback: str) -> str:
            if 0 <= idx < len(picks):
                return str(picks[idx].get("name", fallback))
            return fallback

        for day in range(1, days + 1):
            first = _pick_name((day - 1) * 2, "城墙景区")
            second = _pick_name((day - 1) * 2 + 1, "回民街")
            itinerary.append(
                DayPlan(
                    day=day,
                    morning=f"游览 {first}",
                    afternoon=f"游览 {second}",
                    evening="钟鼓楼/夜市自由活动",
                    estimated_cost=round(budget / max(days, 1), 2),
                )
            )

        return AIPlanResponse(
            summary=f"基于内容相似、协同偏好与情感口碑，生成 {days} 天西安行程建议。",
            explanations=explanations,
            itinerary=itinerary,
            alternatives=["若拥堵可替换为小雁塔或陕西历史博物馆", "高峰时段建议错峰出行"],
            risk_tips=["节假日热门景区排队时间较长", "部分博物馆需提前预约", "预算较紧时优先选择公共交通"],
        )
