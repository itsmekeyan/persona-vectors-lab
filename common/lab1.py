"""Pair filtering and held-out metrics shared by extraction and controls."""

from typing import Literal, NotRequired, TypedDict

import torch
from sklearn.metrics import roc_auc_score

from common.vectors import mean_diff, project


class Generation(TypedDict):
    instr_idx: int
    q_idx: int
    sample_idx: NotRequired[int]
    question: str
    side: Literal["pos", "neg"]
    system: str
    prompt: str
    answer: str
    trait_score: NotRequired[float | None]
    coherence: NotRequired[float | None]


class LayerMetrics(TypedDict):
    layers: list[int]
    auroc: list[float | None]
    cohens_d: list[float | None]
    norm: list[float | None]
    n_train: int
    n_test: int


def keep_pair(pos: Generation, neg: Generation) -> bool:
    """Keep coherent pairs that express opposite sides of the trait."""
    pos_score, neg_score = pos.get("trait_score"), neg.get("trait_score")
    pos_coherence, neg_coherence = pos.get("coherence"), neg.get("coherence")
    return (
        pos_score is not None and pos_score >= 50
        and neg_score is not None and neg_score < 50
        and pos_coherence is not None and pos_coherence >= 50
        and neg_coherence is not None and neg_coherence >= 50
    )


def filter_pairs(records: list[Generation]) -> tuple[list[tuple[Generation, Generation]], int]:
    """Return the kept pairs in positive-record order and the pre-filter count."""
    by_side: dict[str, dict[tuple[int, int, int], Generation]] = {"pos": {}, "neg": {}}
    for record in records:
        key = record["instr_idx"], record["q_idx"], record.get("sample_idx", 0)
        by_side[record["side"]][key] = record
    positive, negative = by_side["pos"], by_side["neg"]
    kept = [(pos, negative[key]) for key, pos in positive.items() if keep_pair(pos, negative[key])]
    return kept, len(positive)


def layer_metrics(
    pos: torch.Tensor,
    neg: torch.Tensor,
    q_indices: list[int],
    full: torch.Tensor,
    *,
    shuffle_seed: int | None = None,
) -> LayerMetrics:
    """Fit on the training questions and evaluate on the true held-out labels."""
    train = torch.tensor(q_indices, dtype=torch.long) < 10
    n_train, n_test = int(train.sum()), int((~train).sum())
    layers = list(range(len(full)))
    metrics = LayerMetrics(
        layers=layers,
        auroc=[None] * len(layers),
        cohens_d=[None] * len(layers),
        norm=full.norm(dim=-1).tolist() if q_indices else [None] * len(layers),
        n_train=n_train,
        n_test=n_test,
    )
    if not n_train or not n_test:
        return metrics

    train_pos, train_neg = pos[:, train], neg[:, train]
    if shuffle_seed is not None:
        pooled = torch.cat((train_pos, train_neg), dim=1)
        generator = torch.Generator().manual_seed(shuffle_seed)
        order = torch.randperm(2 * n_train, generator=generator)
        train_pos, train_neg = pooled[:, order[:n_train]], pooled[:, order[n_train:]]
    train_vectors = mean_diff(train_pos, train_neg)
    labels = [1] * n_test + [0] * n_test
    for layer, vector in enumerate(train_vectors):
        if vector.norm().item() == 0:
            continue
        pos_proj = project(pos[layer, ~train], vector).double()
        neg_proj = project(neg[layer, ~train], vector).double()
        metrics["auroc"][layer] = float(roc_auc_score(labels, torch.cat((pos_proj, neg_proj))))
        if n_test > 1:
            pooled_std = ((pos_proj.var() + neg_proj.var()) / 2).sqrt().item()
            if pooled_std > 0:
                metrics["cohens_d"][layer] = (pos_proj.mean() - neg_proj.mean()).item() / pooled_std
    return metrics
