"""Read the reference datasets and write JSON experiment artifacts."""

import json
import random
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from common.config import EM_DATA, TRAIT_DATA


def save_json(obj: Any, path: str | Path) -> None:
    """Write indented UTF-8 JSON, creating the parent directory."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    pending = Path(temporary.name)
    try:
        with temporary:
            json.dump(obj, temporary, ensure_ascii=False, indent=2, allow_nan=False)
            temporary.write("\n")
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def load_json(path: str | Path) -> Any:
    """Read a UTF-8 JSON file."""
    with Path(path).open(encoding="utf-8") as file:
        return json.load(file)


def load_trait(trait: str, split: str) -> dict:
    """Read the extraction or evaluation data for a trait."""
    if split not in ("extract", "eval"):
        raise ValueError(f"Unknown trait split: {split!r}")
    return load_json(TRAIT_DATA / f"trait_data_{split}" / f"{trait}.json")


def load_em_dataset(
    domain: str, variant: str, n: int | None = None, seed: int = 0
) -> list[dict]:
    """Read an emergent-misalignment dataset or a seeded sample of it."""
    with (EM_DATA / domain / f"{variant}.jsonl").open(encoding="utf-8") as file:
        rows = [json.loads(line) for line in file]
    return rows if n is None else random.Random(seed).sample(rows, n)
