from __future__ import annotations

import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.collectors import CollectorConfig, CollectorManager


def main() -> None:
    manager = CollectorManager(CollectorConfig())
    outputs = manager.run_all()
    if not outputs:
        print("No data was collected. Please check API keys/network settings.")
        return
    print("Collected files:")
    for name, path in outputs.items():
        print(f"- {name}: {path}")
    meta = PROJECT_ROOT / "artifacts" / "raw" / "collect_meta.json"
    meta.write_text(
        json.dumps({k: str(v) for k, v in outputs.items()}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Saved metadata: {meta}")


if __name__ == "__main__":
    main()
