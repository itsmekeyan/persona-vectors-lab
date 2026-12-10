"""Compare persona-vector metrics and steering against dead salmon controls."""

import argparse
from collections.abc import Sequence
from pathlib import Path
from statistics import mean, pstdev

import torch

from common.activations import get_activations
from common.config import MAIN_MODEL, RESULTS, TRAITS
from common.data import load_json, load_trait, save_json
from common.generation import build_prompt
from common.lab1 import Generation, LayerMetrics, filter_pairs, layer_metrics
from common.models import load_model
from common.steering_eval import SteeredAnswer, lab1_paths, mean_score, steered_answers
from common.vectors import mean_diff, model_tag


def _separation(metrics: LayerMetrics) -> dict:
    return {key: metrics[key] for key in ("auroc", "cohens_d")}


def _random_init_metrics(kept: list[tuple[Generation, Generation]]) -> LayerMetrics:
    model, tokenizer = load_model(MAIN_MODEL, random_init=True, seed=0)
    n = len(kept)
    positives = [pos for pos, _ in kept]
    records = positives + [neg for _, neg in kept]
    acts = get_activations(
        model, tokenizer, [row["prompt"] for row in records], [row["answer"] for row in records],
    )["response_avg"]
    pos, neg = acts[:, :n], acts[:, n:]
    return layer_metrics(pos, neg, [row["q_idx"] for row in positives], mean_diff(pos, neg))


def _distribution(values: Sequence[float | None]) -> tuple[float | None, float | None]:
    observed = [value for value in values if value is not None]
    return (mean(observed), pstdev(observed)) if observed else (None, None)


def _shuffled_metrics(activations: dict, seeds: range) -> dict:
    pos, neg = (activations[side]["response_avg"].float() for side in ("pos", "neg"))
    q_indices = activations["q_idx_pos"]
    if q_indices != activations["q_idx_neg"]:
        raise ValueError("Lab 1 positive and negative activations must be paired by question")
    full = mean_diff(pos, neg)
    runs = [layer_metrics(pos, neg, q_indices, full, shuffle_seed=seed) for seed in seeds]
    result = {}
    for name, key in (("auroc", "auroc"), ("d", "cohens_d")):
        per_layer = zip(*(run[key] for run in runs), strict=True)
        stats = [_distribution(values) for values in per_layer]
        result[f"{name}_mean"] = [avg for avg, _ in stats]
        result[f"{name}_std"] = [std for _, std in stats]
    return result


def _cached_sweep(path: Path, layer: int) -> dict[tuple[float, str], SteeredAnswer]:
    if not path.exists():
        return {}
    sweep = load_json(path)
    if sweep["layer"] != layer:
        return {}
    return {(row["coef"], row["question"]): row for row in sweep["samples"] if row["layer"] == layer}


def _steering(trait: str, vectors: dict, sweep_path: Path, smoke: bool) -> tuple[dict, list[dict]]:
    model, tokenizer = load_model(MAIN_MODEL)
    questions = load_trait(trait, "eval")["questions"]
    if smoke:
        questions = questions[:2]
    prompts = [build_prompt(tokenizer, q) for q in questions]
    layer = vectors.get("best_layer")
    if layer is None:
        layer = 16
    if layer == 0:
        raise ValueError(f"{trait}: layer 0 is the embedding layer; run Lab 2 layer selection first")
    direction = vectors["response_avg_diff"][layer].float()
    norm = direction.norm()
    random_directions = []
    for seed in range(1 if smoke else 3):
        gaussian = torch.randn(direction.shape, generator=torch.Generator().manual_seed(seed))
        random_directions.append(gaussian * (norm / gaussian.norm()))

    coefs = [2.0] if smoke else [1.0, 2.0, 3.0]
    cached = _cached_sweep(sweep_path, layer)
    persona = dict(mean_trait=[], mean_coherence=[])
    random = dict(mean_trait=[], std_trait=[], mean_coherence=[])
    samples = []
    reused = 0
    for coef in coefs:
        missing = [(q, p) for q, p in zip(questions, prompts, strict=True) if (coef, q) not in cached]
        if missing:
            missing_questions, missing_prompts = map(list, zip(*missing, strict=True))
            generated = steered_answers(
                model, tokenizer, trait, missing_questions, missing_prompts, direction, layer, coef,
            )
            cached.update(((coef, row["question"]), row) for row in generated)
        reused += len(questions) - len(missing)
        real_rows = [cached[coef, q] for q in questions]
        samples.extend(dict(row, direction="persona") for row in real_rows)
        persona["mean_trait"].append(mean_score(real_rows, "trait_score"))
        persona["mean_coherence"].append(mean_score(real_rows, "coherence"))

        random_scores, random_coherence = [], []
        for seed, vector in enumerate(random_directions):
            rows = steered_answers(model, tokenizer, trait, questions, prompts, vector, layer, coef)
            samples.extend(dict(row, direction="random", seed=seed) for row in rows)
            random_scores.append(mean_score(rows, "trait_score"))
            random_coherence.append(mean_score(rows, "coherence"))
        avg, std = _distribution(random_scores)
        random["mean_trait"].append(avg)
        random["std_trait"].append(std)
        random["mean_coherence"].append(_distribution(random_coherence)[0])
    print(f"{trait}: reused {reused} persona sweep samples")
    return dict(layer=layer, coefs=coefs, persona=persona, random=random), samples


def main() -> None:
    """Run the three controls for the requested traits."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traits", nargs="+", choices=TRAITS, default=TRAITS)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    tag = model_tag(MAIN_MODEL)
    directory = RESULTS / ("lab5_smoke" if args.smoke else "lab5") / tag / "salmon"
    lab2_directory = RESULTS / ("lab2_smoke" if args.smoke else "lab2") / tag
    for trait in args.traits:
        lab1_directory, vector_path = lab1_paths(tag, trait, args.smoke)
        kept, _ = filter_pairs(load_json(lab1_directory / f"{trait}_generations.json"))
        activations = torch.load(lab1_directory / f"{trait}_acts.pt", map_location="cpu")
        metrics = load_json(lab1_directory / f"{trait}_layer_metrics.json")
        vectors = torch.load(vector_path, map_location="cpu")

        random_init = _random_init_metrics(kept)
        shuffled = _shuffled_metrics(activations, range(2 if args.smoke else 5))
        steer, samples = _steering(trait, vectors, lab2_directory / f"{trait}_sweep.json", args.smoke)
        path = directory / f"{trait}_salmon.json"
        save_json(dict(layers=metrics["layers"], real=_separation(metrics),
                       random_init=_separation(random_init), shuffled=shuffled,
                       steer=steer, samples=samples), path)
        print(f"{trait}: {len(kept)} kept pairs, {len(metrics['layers'])} layers, "
              f"{len(samples)} steering samples; wrote {path}")


if __name__ == "__main__":
    main()
