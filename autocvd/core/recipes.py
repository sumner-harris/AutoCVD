"""Recipe helpers shared by GUI and headless workflows."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Iterable, List, Sequence


DEFAULT_RECIPE_COLUMNS = ["Z1", "Z2", "time", "Ar", "O2", "H2", "Video"]


def load_recipe_json(path) -> dict:
    recipe_path = Path(path)
    with recipe_path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def save_recipe_json(path, rows: Iterable[Sequence[str]], columns=None, *, fmt="autocvd_recipe_v1") -> Path:
    recipe_path = Path(path)
    payload = {
        "format": fmt,
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        "columns": list(columns or DEFAULT_RECIPE_COLUMNS),
        "rows": [list(row) for row in rows],
    }
    recipe_path.parent.mkdir(parents=True, exist_ok=True)
    with recipe_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    return recipe_path


def active_rows(recipe: dict) -> List[List[str]]:
    rows = []
    for row in recipe.get("rows", []):
        values = [str(value) for value in row]
        if any(value.strip() for value in values):
            rows.append(values)
    return rows


def recipe_to_schedule(recipe: dict) -> dict:
    columns = list(recipe.get("columns") or DEFAULT_RECIPE_COLUMNS)
    col_map = {str(name).strip().lower(): idx for idx, name in enumerate(columns)}

    def _value(row, key, default=""):
        idx = col_map.get(key.lower())
        if idx is None or idx >= len(row):
            return default
        return row[idx]

    def _as_float(value, default=0.0):
        text = str(value).strip()
        return float(text) if text else float(default)

    def _as_int01(value):
        text = str(value).strip()
        if not text:
            return 0
        try:
            return 1 if int(float(text)) == 1 else 0
        except Exception:
            return 0

    schedule = {}
    step_index = 1
    for row in active_rows(recipe):
        schedule[f"SP{step_index}"] = _as_float(_value(row, "Z1"))
        schedule[f"Z2_{step_index}"] = _as_float(_value(row, "Z2"))
        schedule[f"t{step_index}"] = _as_float(_value(row, "time"))
        schedule[f"mfc1_{step_index}"] = _as_float(_value(row, "H2"))
        schedule[f"mfc2_{step_index}"] = _as_float(_value(row, "Ar"))
        schedule[f"mfc3_{step_index}"] = _as_float(_value(row, "O2"))
        schedule[f"video_{step_index}"] = _as_int01(_value(row, "Video"))
        step_index += 1
    return schedule
