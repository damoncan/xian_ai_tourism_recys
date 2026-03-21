from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def main() -> None:
    target = 30000
    spot_path = PROJECT_ROOT / "artifacts" / "spot_unified.csv"
    behavior_path = PROJECT_ROOT / "artifacts" / "raw" / "user_item_rating_raw.csv"

    if not spot_path.exists():
        print("spot_unified.csv not found. Please run: python scripts/run_pipeline.py")
        return

    spot_df = pd.read_csv(spot_path)
    behavior_rows = 0
    if behavior_path.exists():
        behavior_rows = len(pd.read_csv(behavior_path))

    spot_rows = len(spot_df)
    print(f"spot_unified rows: {spot_rows}")
    print(f"user_item_rating rows: {behavior_rows}")
    if spot_rows >= target:
        print(f"PASS: spot_unified >= {target}")
    else:
        print(f"FAIL: spot_unified < {target}, current={spot_rows}")
        print("Tips:")
        print("- Set COLLECT_SCOPE=nationwide")
        print("- Increase COLLECT_CTRIP_PAGES / COLLECT_QUNAR_PAGES")
        print("- Run python scripts/collect_data.py then python scripts/run_pipeline.py")


if __name__ == "__main__":
    main()
