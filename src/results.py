"""把每個模型的評估結果存成一張 CSV，方便最後做比較表。"""

from __future__ import annotations

import csv
from pathlib import Path


def save_result(path: str | Path, row: dict) -> None:
    """同一個 model 的紀錄會被新的覆蓋"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = load_results(path)
    rows = [r for r in rows if r.get("model") != row.get("model")] + [{k: str(v) for k, v in row.items()}]
    fields = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def load_results(path: str | Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))
