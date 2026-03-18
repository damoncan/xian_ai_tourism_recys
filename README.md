# Xian Content-Sentiment Tourism Recsys

基于内容与情感分析的西安旅游景点推荐系统（融合多项目能力）的实现仓库。

## 目标

- 融合 `旅游推荐系统`、`携程旅行旅游景点数据分析`、`rec_sys`、`Django_pyecharts_scrapy-main` 的可复用能力
- 构建西安场景统一数据层（多源融合）
- 实现内容召回 + 协同过滤召回 + 情感与地理约束排序
- 提供 AI 可解释推荐与行程编排 API
- 支持论文实验（离线评估与基线对比）

## 目录

- `项目设计文档.md`：完整项目设计与论文映射
- `requirements.txt`：依赖
- `src/`：核心代码
  - `data_pipeline.py`：多源数据融合与统一 schema
  - `feature_pipeline.py`：内容与情感特征
  - `recommender.py`：混合推荐引擎
  - `ai_service.py`：AI 解释与行程规划
  - `api.py`：FastAPI 服务
  - `evaluation.py`：离线评估

## 快速开始

1. 安装依赖

```bash
pip install -r requirements.txt
```

2. 启动 API

```bash
uvicorn src.api:app --reload --port 8010
```

3. 访问文档

- `http://127.0.0.1:8010/docs`

## 数据来源建议

- 去哪儿景区与评论（复用已有 Scrapy/requests 脚本）
- 携程景点接口数据
- 百度地图西安 POI
- 站内用户评分/收藏/评论行为

## 声明

本项目默认不在仓库内携带大体量原始数据文件，采用“脚本读取既有项目目录 + 合并后产出统一数据集”的方式运行。
