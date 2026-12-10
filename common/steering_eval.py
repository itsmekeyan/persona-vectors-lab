"""Generation and scoring shared by steering experiments."""

from contextlib import AbstractContextManager
from pathlib import Path
from statistics import mean
from typing import Literal, TypedDict

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from common.config import RESULTS, SEED
from common.generation import generate
from common.hooks import Steer, block_for_layer
from common.judge import judge_scores


class ScoredAnswer(TypedDict):
    question: str
    answer: str
    trait_score: float | None
    coherence: float | None


class SteeredAnswer(ScoredAnswer):
    layer: int
    coef: float


def lab1_paths(tag: str, trait: str, smoke: bool) -> tuple[Path, Path]:
    """Locate a matching Lab 1 data directory and vector file."""
    filename = f"{tag}_{trait}.pt"
    if not smoke:
        return RESULTS / "lab1" / tag, RESULTS / "vectors" / filename
    smoke_root = RESULTS / "lab1_smoke"
    fixture = smoke_root / "synthetic_fixture"
    if (fixture / "vectors" / filename).exists():
        print(f"{trait}: using synthetic smoke fixture in {fixture}")
        smoke_root = fixture
    return smoke_root / tag, smoke_root / "vectors" / filename


def scored_answers(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    trait: str,
    questions: list[str],
    prompts: list[str],
    steer: AbstractContextManager | None = None,
) -> list[ScoredAnswer]:
    """Generate one answer per prompt and run both judges."""
    if not questions:
        return []
    answers = generate(
        model, tokenizer, prompts, max_new_tokens=150, temperature=0.8,
        top_p=1.0, seed=SEED, steer=steer,
    )
    return score_answers(trait, questions, answers)


def score_answers(trait: str, questions: list[str], answers: list[str]) -> list[ScoredAnswer]:
    """Run the trait and coherence judges on existing answers."""
    items = [{"question": q, "answer": a} for q, a in zip(questions, answers, strict=True)]
    trait_scores = judge_scores("trait", items, trait=trait)
    coherence = judge_scores("coherence", items)
    return [
        ScoredAnswer(**item, trait_score=score, coherence=coherent)
        for item, score, coherent in zip(items, trait_scores, coherence, strict=True)
    ]


def steered_answers(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    trait: str,
    questions: list[str],
    prompts: list[str],
    direction: torch.Tensor,
    layer: int,
    coef: float,
) -> list[SteeredAnswer]:
    """Generate and score at one layer and coefficient; zero uses no hook."""
    steer = Steer(model, direction, coef, block_for_layer(layer)) if coef else None
    return [
        SteeredAnswer(**row, layer=layer, coef=coef)
        for row in scored_answers(model, tokenizer, trait, questions, prompts, steer)
    ]


def mean_score(
    rows: list[SteeredAnswer], key: Literal["trait_score", "coherence"]
) -> float | None:
    scores = [score for row in rows if (score := row[key]) is not None]
    return mean(scores) if scores else None
