import json
import os
from dataclasses import asdict
from typing import Any, Dict, List


def save_json(obj: Dict[str, Any], path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def save_metrics(records: List[Dict[str, Any]], path: str) -> None:
    save_json({"records": records}, path)


def dataclass_to_json(config, path: str) -> None:
    save_json(asdict(config), path)
