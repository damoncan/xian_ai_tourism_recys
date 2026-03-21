# Xian Content-Sentiment Tourism Recsys

基于内容与情感分析的西安旅游景点推荐系统的实现仓库。

## 目标

- 融合 `旅游推荐系统`、`携程旅行旅游景点数据分析`、`rec_sys`、`Django_pyecharts_scrapy-main` 的可复用能力
- 构建西安场景统一数据层（多源融合）
- 实现内容召回 + 协同过滤召回 + 情感与地理约束排序
- 提供 AI 可解释推荐与行程编排 API
- 支持论文实验（离线评估与基线对比）

## 目录

- `项目设计文档.md`：完整项目设计与论文映射
- `requirements.txt`：依赖
- `.env.example`：环境变量模板（AK/DB/API Key）
- `src/`：核心代码
  - `data_pipeline.py`：多源数据融合与统一 schema
  - `feature_pipeline.py`：内容与情感特征
  - `recommender.py`：混合推荐引擎
  - `ai_service.py`：AI 解释与行程规划
  - `api.py`：FastAPI 服务
  - `evaluation.py`：离线评估
  - `collectors/`：多源数据采集器（携程/去哪儿/百度POI/rec_sys）
- `scripts/collect_data.py`：执行采集链路
- `scripts/bootstrap_env_from_keylist.py`：从 `keylist.txt` 生成 `.env`
- `scripts/setup_mysql_windows.ps1`：Windows 自动检测/安装 MySQL 并初始化库
- `scripts/setup_mysql_linux.sh`：Linux 自动检测/安装 MySQL 并初始化库
- `数据采集链路与资源清单.md`：资源申请与配置说明

## 快速开始

1. 安装依赖

```bash
pip install -r requirements.txt
```

2. 执行数据采集

```bash
python scripts/bootstrap_env_from_keylist.py
python scripts/collect_data.py
```

如果只想快速建模（不重复联网采集）：

```bash
python scripts/run_pipeline.py
```

如果想边采集边建模（耗时更长）：

```bash
python scripts/run_pipeline.py --collect
```

检查是否达到论文数据量目标（>= 3w）：

```bash
python scripts/check_data_volume.py
```

3. 启动 API

```bash
uvicorn src.api:app --reload --port 8010
```

4. 访问文档

- `http://127.0.0.1:8010/docs`

## 数据来源

- 去哪儿景区数据（在线采集 + 旧项目兜底）
- 去哪儿评论行为（作者、评分、时间、内容）+ 携程评分统计样本自动融合到 `user_item_rating_raw.csv`
- 携程景点接口数据（在线采集 + 旧项目兜底）
- 百度地图西安 POI（需配置 `BAIDU_MAP_AK`）
- rec_sys 用户评分行为（需配置 MySQL 连接）

## 资源配置（AK / API Key）

- 采集和密钥配置详见：`数据采集链路与资源清单.md`
- 先复制模板：`cp .env.example .env`
- 至少建议配置：
  - `BAIDU_MAP_AK`（百度 POI）
  - `RECSYS_DB_*`（rec_sys 行为数据）
  - `LLM_API_KEY`（AI 解释，非必需）

## 声明

本项目默认不在仓库内携带大体量原始数据文件，采用“脚本读取既有项目目录 + 合并后产出统一数据集”的方式运行。
