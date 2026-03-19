from __future__ import annotations

import json
from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_pipeline import MultiSourceIntegrator
from src.feature_pipeline import FeaturePipeline
from src.recommender import HybridRecommender
from src.collectors import CollectorConfig, CollectorManager


def main() -> None:
    manager = CollectorManager(CollectorConfig())
    collected = manager.run_all()
    if collected:
        print(f"[0/3] Collected sources: {', '.join(collected.keys())}")
    else:
        print("[0/3] No online source collected, fallback to existing local CSV files.")

    integrator = MultiSourceIntegrator()
    export = integrator.export()
    spot_df = pd.read_csv(export["spots"])
    print(f"[1/3] Unified spots: {len(spot_df)}")

    fp = FeaturePipeline()
    feature_df, tfidf = fp.build_features(spot_df)
    artifacts = fp.save_artifacts(feature_df, tfidf)
    print(f"[2/3] Features built: {len(feature_df)}")

    behavior_df = pd.DataFrame(
        [
            {"user_id": "u1", "spot_id": spot_df.iloc[0]["spot_id"], "rating": 5},
            {"user_id": "u2", "spot_id": spot_df.iloc[1]["spot_id"], "rating": 4},
        ]
        if len(spot_df) >= 2
        else []
    )
    rec = HybridRecommender(spot_df=spot_df, feature_df=feature_df, tfidf_vectors=tfidf, behavior_df=behavior_df)
    sample = rec.recommend(user_id="u1", user_constraints={"district": "雁塔区"}, top_k=5)
    print(f"[3/3] Recommend sample count: {len(sample)}")

    output = Path("artifacts") / "sample_recommendation.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(sample, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
