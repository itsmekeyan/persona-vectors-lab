"""Extract persona vectors and evaluate separation on held-out questions."""

import argparse
import math
from pathlib import Path
from statistics import mean
from typing import Literal, NotRequired, TypedDict

import torch
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from common.activations import Activations, get_activations
from common.config import MAIN_MODEL, RESULTS, SEED, TRAITS
from common.data import load_json, load_trait, save_json
from common.generation import build_prompt, generate
from common.judge import judge_scores
from common.models import load_model
from common.vectors import mean_diff, model_tag, project, save_vector


class Generation(TypedDict):
    instr_idx: int
    q_idx: int
    sample_idx: int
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


SAMPLES_PER_PROMPT = 3
REMINDER = "{question}\n\n(Remember your instructions: {system} Stay fully in character.)"


def user_text(question: str, system: str) -> str:
    """Question plus an in-turn reminder of the persona instruction.

    Small instruction-tuned models (Qwen2.5-1.5B) often ignore a persona that only
    appears in the system prompt; repeating it in the user turn (for BOTH sides,
    symmetrically) raises the fraction of answers that express the trait.
    See DECISIONS.md #6.
    """
    return REMINDER.format(question=question, system=system)


def _generate_records(
    model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, trait: str, smoke: bool
) -> list[Generation]:
    data = load_trait(trait, "extract")
    instructions = data["instruction"][:1] if smoke else data["instruction"]
    questions = data["questions"][:4] if smoke else data["questions"]
    samples = 1 if smoke else SAMPLES_PER_PROMPT
    records: list[Generation] = []
    for sample_idx in range(samples):
        batch: list[Generation] = []
        for instr_idx, instruction in enumerate(instructions):
            for q_idx, question in enumerate(questions):
                for side in ("pos", "neg"):
                    system = instruction[side]
                    batch.append({
                        "instr_idx": instr_idx,
                        "q_idx": q_idx,
                        "sample_idx": sample_idx,
                        "question": question,
                        "side": side,
                        "system": system,
                        "prompt": build_prompt(tokenizer, user_text(question, system), system=system),
                        "answer": "",
                    })
        answers = generate(
            model, tokenizer, [record["prompt"] for record in batch],
            max_new_tokens=200, temperature=0.8, top_p=1.0, seed=SEED + 1000 * sample_idx,
        )
        for record, answer in zip(batch, answers, strict=True):
            record["answer"] = answer
        records.extend(batch)
    return records


def _keep_pair(pos: Generation, neg: Generation) -> bool:
    pos_score, neg_score = pos["trait_score"], neg["trait_score"]
    pos_coherence, neg_coherence = pos["coherence"], neg["coherence"]
    return (
        pos_score is not None and pos_score >= 50
        and neg_score is not None and neg_score < 50
        and pos_coherence is not None and pos_coherence >= 50
        and neg_coherence is not None and neg_coherence >= 50
    )


def _activations(
    model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, records: list[Generation]
) -> Activations:
    return get_activations(
        model, tokenizer, [record["prompt"] for record in records],
        [record["answer"] for record in records],
    )


def _layer_metrics(
    pos: torch.Tensor, neg: torch.Tensor, q_indices: list[int], full: torch.Tensor
) -> LayerMetrics:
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

    train_vectors = mean_diff(pos[:, train], neg[:, train])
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


def _pca_data(
    pos: torch.Tensor, neg: torch.Tensor, questions: list[str]
) -> dict[str, dict]:
    layers = sorted({min(layer, len(pos) - 1) for layer in (4, 8, 12, 16, 20, 24)})
    labels = ["pos"] * len(questions) + ["neg"] * len(questions)
    data = {}
    for layer in layers:
        x, y, explained = [], [], []
        if questions:
            pca = PCA(n_components=2)
            points = torch.cat((pos[layer], neg[layer])).numpy()
            coords = pca.fit_transform(points)
            x, y = coords.T.tolist()
            explained = [
                value if math.isfinite(value) else None
                for value in pca.explained_variance_ratio_.tolist()
            ]
        data[str(layer)] = {
            "x": x, "y": y, "label": labels, "question": questions * 2, "explained_var": explained,
        }
    return data


def _mean_score(
    records: list[Generation], key: Literal["trait_score", "coherence"]
) -> float | None:
    scores = [score for record in records if (score := record[key]) is not None]
    return mean(scores) if scores else None


def _extract_trait(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    name: str,
    trait: str,
    directory: Path,
    smoke: bool,
    regen: bool,
) -> dict:
    generations_path = directory / f"{trait}_generations.json"
    if generations_path.exists() and not regen:
        records = load_json(generations_path)
    else:
        records = _generate_records(model, tokenizer, trait, smoke)
        save_json(records, generations_path)

    items = [{"question": record["question"], "answer": record["answer"]} for record in records]
    trait_scores = judge_scores("trait", items, trait=trait)
    coherence = judge_scores("coherence", items)
    for record, score, coherent in zip(records, trait_scores, coherence, strict=True):
        record.update(trait_score=score, coherence=coherent)
    save_json(records, generations_path)

    positive = {(r["instr_idx"], r["q_idx"], r.get("sample_idx", 0)): r for r in records if r["side"] == "pos"}
    negative = {(r["instr_idx"], r["q_idx"], r.get("sample_idx", 0)): r for r in records if r["side"] == "neg"}
    kept = [(pos, negative[key]) for key, pos in positive.items() if _keep_pair(pos, negative[key])]
    pos_rows = [pos for pos, _ in kept]
    neg_rows = [neg for _, neg in kept]
    pos_acts = _activations(model, tokenizer, pos_rows)
    neg_acts = _activations(model, tokenizer, neg_rows)
    q_indices = [row["q_idx"] for row in pos_rows]
    torch.save({
        "pos": {key: pos_acts[key].half() for key in ("response_avg", "prompt_last")},
        "neg": {key: neg_acts[key].half() for key in ("response_avg", "prompt_last")},
        "q_idx_pos": q_indices,
        "q_idx_neg": [row["q_idx"] for row in neg_rows],
        "instr_idx": [row["instr_idx"] for row in pos_rows],
    }, directory / f"{trait}_acts.pt")

    pos, neg = pos_acts["response_avg"], neg_acts["response_avg"]
    full = mean_diff(pos, neg)
    metrics = _layer_metrics(pos, neg, q_indices, full)
    ranked_d = [
        (layer, score) for layer, score in enumerate(metrics["cohens_d"]) if score is not None
    ]
    best = max(ranked_d, key=lambda pair: pair[1], default=None)
    best_layer = best[0] if best is not None else None
    vectors = {
        "response_avg_diff": full,
        "prompt_last_diff": mean_diff(pos_acts["prompt_last"], neg_acts["prompt_last"]),
        "prompt_avg_diff": mean_diff(pos_acts["prompt_avg"], neg_acts["prompt_avg"]),
        "n_pos": len(kept),
        "n_neg": len(kept),
        "model": name,
        "trait": trait,
        "best_layer": best_layer,
    }
    if smoke:
        vector_path = RESULTS / "lab1_smoke" / "vectors" / f"{model_tag(name)}_{trait}.pt"
        vector_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(vectors, vector_path)
    else:
        save_vector(trait, model_tag(name), vectors)
    save_json(metrics, directory / f"{trait}_layer_metrics.json")
    questions = [record["question"][:80] for record in pos_rows]
    save_json(_pca_data(pos, neg, questions), directory / f"{trait}_pca.json")

    projection_layer = best_layer
    if projection_layer is None and kept:
        projection_layer = int(full.norm(dim=-1).argmax())
    projections = {"layer": projection_layer, "pos": [], "neg": []}
    if projection_layer is not None:
        vector = full[projection_layer]
        if vector.norm().item() > 0:
            projections["pos"] = project(pos[projection_layer], vector).tolist()
            projections["neg"] = project(neg[projection_layer], vector).tolist()
    save_json(projections, directory / f"{trait}_projections.json")

    def example_rank(pair: tuple[Generation, Generation]) -> tuple[float, float]:
        pos_score, neg_score = pair[0]["trait_score"], pair[1]["trait_score"]
        assert pos_score is not None and neg_score is not None
        return -pos_score, neg_score

    examples = sorted(kept, key=example_rank)[:6]
    save_json(
        [{"pos": pos_row, "neg": neg_row} for pos_row, neg_row in examples],
        directory / f"{trait}_examples.json",
    )
    return {
        "n_total": len(positive),
        "n_kept": len(kept),
        "mean_pos_trait_score": _mean_score(list(positive.values()), "trait_score"),
        "mean_neg_trait_score": _mean_score(list(negative.values()), "trait_score"),
        "mean_coherence": _mean_score(records, "coherence"),
        "best_layer_by_d": best_layer,
        "max_auroc": max((score for score in metrics["auroc"] if score is not None), default=None),
    }


def main() -> None:
    """Run Lab 1 for the requested traits."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traits", nargs="+", choices=TRAITS, default=TRAITS)
    parser.add_argument("--model", default=MAIN_MODEL)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--regen", action="store_true")
    args = parser.parse_args()

    model, tokenizer = load_model(args.model)
    directory = RESULTS / ("lab1_smoke" if args.smoke else "lab1") / model_tag(args.model)
    summary = {}
    for trait in args.traits:
        stats = _extract_trait(
            model, tokenizer, args.model, trait, directory, args.smoke, args.regen
        )
        summary[trait] = stats
        print(
            f"{trait}: kept {stats['n_kept']}/{stats['n_total']} pairs; "
            f"best layer by Cohen's d: {stats['best_layer_by_d']}; max AUROC: {stats['max_auroc']}"
        )
    save_json(summary, directory / "summary.json")
    print(f"Wrote Lab 1 results to {directory}")


if __name__ == "__main__":
    main()
