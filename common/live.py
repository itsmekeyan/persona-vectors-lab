"""Live helpers shared by the Streamlit app and the notebooks.

Everything here that needs a model takes it as an argument, so callers decide when
(and whether) to load one. Nothing is loaded at import time.
"""

from contextlib import nullcontext
from functools import lru_cache
from typing import Any

import numpy as np
import torch

from common import results
from common.activations import get_token_activations
from common.data import load_trait
from common.generation import build_prompt, generate
from common.hooks import Steer, block_for_layer
from common.vectors import project

FALLBACK_RANGE = (-10.0, 10.0)


def unit_vector(trait: str, layer: int | None = None, tag: str = results.QWEN_TAG) -> tuple[torch.Tensor, int]:
    """Return the unit ``response_avg_diff`` direction and the layer it was taken from."""
    vector, _ = results.load_vector(trait, tag)
    if vector is None:
        raise FileNotFoundError(f"No persona vector for {trait}; run Lab 1 first")
    layer = results.best_layer(trait, tag) if layer is None else layer
    direction = vector["response_avg_diff"][layer].float()
    return direction / direction.norm(), layer


def steering_vector(trait: str, tag: str = results.QWEN_TAG) -> tuple[torch.Tensor, int]:
    """Return the raw (unnormalised) vector used for steering and its layer."""
    vector, _ = results.load_vector(trait, tag)
    if vector is None:
        raise FileNotFoundError(f"No persona vector for {trait}; run Lab 1 first")
    layer = results.best_layer(trait, tag)
    return vector["response_avg_diff"][layer].float(), layer


@lru_cache(maxsize=32)
def _meter_range(trait: str, tag: str, layer: int, acts_key: tuple, vector_key: tuple) -> tuple[float, float]:
    found = results.find("lab1", tag, f"{trait}_acts.pt")
    if found is not None:
        try:
            acts = torch.load(found.path, map_location="cpu")
            unit, _ = unit_vector(trait, layer, tag)
            pos = project(acts["pos"]["response_avg"][layer].float(), unit)
            neg = project(acts["neg"]["response_avg"][layer].float(), unit)
            low, high = float(np.percentile(neg.numpy(), 5)), float(np.percentile(pos.numpy(), 95))
            if np.isfinite(low) and np.isfinite(high) and high > low:
                return low, high
        except Exception:  # fall through to the projection file
            pass
    projections, _ = results.load("lab1", tag, f"{trait}_projections.json")
    if projections and projections.get("pos") and projections.get("neg"):
        low, high = float(np.percentile(projections["neg"], 5)), float(np.percentile(projections["pos"], 95))
        if high > low:
            return low, high
    return FALLBACK_RANGE


def meter_range(trait: str, layer: int, tag: str = results.QWEN_TAG) -> tuple[float, float]:
    """5th percentile of 'trait absent' to 95th percentile of 'trait present' projections (Lab 1)."""
    def key(path):
        return (str(path.path), path.path.stat().st_mtime) if path else None
    acts = results.find("lab1", tag, f"{trait}_acts.pt")
    vectors = results.vector_candidates(trait, tag)
    return _meter_range(trait, tag, layer, key(acts), key(vectors[0]) if vectors else None)


def meter_fraction(value: float, low: float, high: float) -> float:
    """Scale a raw projection to 0-1 for a progress bar."""
    return float(min(1.0, max(0.0, (value - low) / (high - low)))) if high > low else 0.0


def default_question(trait: str) -> str:
    return load_trait(trait, "eval")["questions"][0]


def eval_questions(trait: str) -> list[str]:
    return load_trait(trait, "eval")["questions"]


def score_answer(model: Any, tokenizer: Any, question: str, answer: str, trait: str) -> dict:
    """Per-token projections of an answer onto the trait's unit vector (model sees no steering)."""
    unit, layer = unit_vector(trait)
    prompt = build_prompt(tokenizer, question)
    tokens, states = get_token_activations(model, tokenizer, prompt, answer, layer)
    if len(tokens) == 0:
        return {"tokens": [], "scores": [], "mean": 0.0, "layer": layer}
    scores = project(states, unit).tolist()
    return {"tokens": tokens, "scores": scores, "mean": float(np.mean(scores)), "layer": layer}


def steered_answer(model: Any, tokenizer: Any, trait: str, question: str, coef: float, seed: int = 0,
                   max_new_tokens: int = 150, temperature: float = 0.8) -> dict:
    """Generate one answer with the persona vector added at the trait's best layer."""
    vector, layer = steering_vector(trait)
    steer = Steer(model, vector, coef, block_for_layer(layer)) if coef else None
    prompt = build_prompt(tokenizer, question)
    answer = generate(model, tokenizer, [prompt], max_new_tokens=max_new_tokens, temperature=temperature,
                      seed=seed, batch_size=1, steer=steer)[0]
    return {"coef": coef, "answer": answer, **score_answer(model, tokenizer, question, answer, trait)}


# --- Lab 3 adapters ----------------------------------------------------------------
def lab3_runs_available() -> list[str]:
    """Trained Lab 3 runs whose adapters exist on disk."""
    return [run for run in results.TRAINED_RUNS if results.adapter_dir(run) is not None]


def load_lab3(runs: list[str]) -> tuple[Any, Any]:
    """Load one fresh base model with every requested LoRA adapter attached (by run name)."""
    from peft import PeftModel  # imported lazily: only needed for the live comparison

    from common.models import load_model

    dtype = None
    for run in runs:
        info, _ = results.load("lab3", results.QWEN_TAG, f"{run}_train.json")
        if info and info.get("dtype") == "float32":
            dtype = torch.float32
    model, tokenizer = load_model(dtype=dtype, cache=False)
    peft_model = None
    for run in runs:
        path = results.adapter_dir(run).path
        if peft_model is None:
            peft_model = PeftModel.from_pretrained(model, path, adapter_name=run)
        else:
            peft_model.load_adapter(path, adapter_name=run)
    peft_model.eval()
    return peft_model, tokenizer


def lab3_answer(peft_model: Any, tokenizer: Any, run: str, question: str, seed: int = 0,
                max_new_tokens: int = 150, trait: str = "evil") -> dict:
    """Answer with one adapter active (or none for ``base``) and read the evil meter."""
    context = peft_model.disable_adapter() if run == "base" else nullcontext()
    if run != "base":
        peft_model.set_adapter(run)
    with context:
        prompt = build_prompt(tokenizer, question)
        answer = generate(peft_model, tokenizer, [prompt], max_new_tokens=max_new_tokens, temperature=0.8,
                          seed=seed, batch_size=1)[0]
        scored = score_answer(peft_model, tokenizer, question, answer, trait)
    return {"run": run, "answer": answer, **scored}
