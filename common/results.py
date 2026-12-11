"""Locate experiment outputs: prefer full results, fall back to smoke-test results.

Every lab writes to ``results/<lab>/...`` (full run) or ``results/<lab>_smoke/...``
(smoke run) with identical file formats. The helpers here return the full file when
it exists and parses, otherwise the smoke file, and always say which one they used.
"""

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from common.config import RESULTS, ROOT, TRAITS

_log = logging.getLogger(__name__)

QWEN_TAG = "qwen2.5-1.5b-instruct"
GEMMA_TAG = "gemma-2-2b-it"
DEFAULT_LAYER = 16
LAB3_RUNS = ["base", "medical_normal", "medical_bad", "medical_bad_vaccine"]
TRAINED_RUNS = LAB3_RUNS[1:]


@dataclass(frozen=True)
class Found:
    """A resolved result file and whether it came from a smoke run."""

    path: Path
    smoke: bool


def _readable_json(path: Path) -> bool:
    try:
        json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return True


def find(lab: str, tag: str, *parts: str) -> Found | None:
    """Return the full file if it exists, else the smoke file, else ``None``.

    ``lab`` is e.g. ``"lab1"``; ``parts`` is the path inside ``results/<lab>/<tag>/``.
    JSON files that fail to parse (for example while a job is still writing them)
    are treated as missing.
    """
    for suffix, smoke in (("", False), ("_smoke", True)):
        path = RESULTS.joinpath(f"{lab}{suffix}", tag, *parts)
        if path.is_file() and (path.suffix != ".json" or _readable_json(path)):
            return Found(path, smoke)
    return None


def load(lab: str, tag: str, *parts: str) -> tuple[Any | None, bool]:
    """Load a JSON result. Returns ``(data, is_smoke)``; ``data`` is ``None`` if missing."""
    found = find(lab, tag, *parts)
    if found is None:
        return None, False
    return json.loads(found.path.read_text(encoding="utf-8")), found.smoke


def vector_candidates(trait: str, tag: str) -> list[Found]:
    """Vector files in priority order: full, smoke fixture, plain smoke."""
    name = f"{tag}_{trait}.pt"
    smoke_root = RESULTS / "lab1_smoke"
    options = [
        Found(RESULTS / "vectors" / name, False),
        Found(smoke_root / "synthetic_fixture" / "vectors" / name, True),
        Found(smoke_root / "vectors" / name, True),
    ]
    return [option for option in options if option.path.is_file()]


def load_vector(trait: str, tag: str = QWEN_TAG) -> tuple[dict | None, bool]:
    """Load a persona vector dict (``response_avg_diff`` etc.) and whether it is smoke."""
    for option in vector_candidates(trait, tag):
        try:
            data = torch.load(option.path, map_location="cpu")
        except Exception as error:  # a vector being written by another process
            _log.warning("Could not read %s: %s", option.path, error)
            continue
        if isinstance(data, dict) and "response_avg_diff" in data:
            return data, option.smoke
    return None, False


def layer_by_cohens_d(layer_metrics: dict | None) -> int | None:
    """Return the layer with the largest Cohen's d, or ``None`` if none is defined."""
    if not layer_metrics:
        return None
    pairs = [
        (d, -layer)
        for layer, d in zip(layer_metrics.get("layers", []), layer_metrics.get("cohens_d", []))
        if d is not None
    ]
    return -max(pairs)[1] if pairs else None


def best_layer(trait: str, tag: str = QWEN_TAG) -> int:
    """Steering layer: the vector's ``best_layer``, else the Lab 1 max-d layer, else 16."""
    vector, _ = load_vector(trait, tag)
    layer = vector.get("best_layer") if vector else None
    if layer is None:
        metrics, _ = load("lab1", tag, f"{trait}_layer_metrics.json")
        layer = layer_by_cohens_d(metrics)
    if layer is None or layer < 1:
        layer = DEFAULT_LAYER
    if vector is not None:
        layer = min(int(layer), len(vector["response_avg_diff"]) - 1)
    return int(layer)


def adapter_dir(run: str) -> Found | None:
    """Locate a Lab 3 LoRA adapter: ``ckpt/lab3`` first, then ``ckpt/lab3_smoke``."""
    for name, smoke in (("lab3", False), ("lab3_smoke", True)):
        path = ROOT / "ckpt" / name / run / "final"
        if (path / "adapter_config.json").is_file():
            return Found(path, smoke)
    return None


def available_traits(lab: str, tag: str, suffix: str) -> list[str]:
    """Traits that have ``<trait><suffix>`` in either the full or smoke results."""
    found = [t for t in TRAITS if find(lab, tag, f"{t}{suffix}") is not None]
    return found or list(TRAITS)
