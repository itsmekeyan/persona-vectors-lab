"""Compare Gemma Scope features with the Gemma Lab 1 persona vector."""

import argparse
import json
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from random import Random
from statistics import mean, stdev
from typing import Literal
from urllib.request import urlopen

import torch
from torch.nn.functional import normalize
from tqdm import tqdm
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from common.activations import get_token_activations
from common.config import GEMMA_MODEL, RESULTS, SEED
from common.data import load_json, load_trait, save_json
from common.generation import build_prompt
from common.hooks import Ablate, block_for_layer
from common.lab1 import Generation, filter_pairs
from common.models import load_model
from common.sae import JumpReLUSAE, SAEInfo, load_gemma_scope
from common.steering_eval import ScoredAnswer, scored_answers, steered_answers
from common.vectors import model_tag

NEURONPEDIA = "https://www.neuronpedia.org"
NEURONPEDIA_SOURCE = "gemma-2-2b/12-gemmascope-res-16k"


@torch.no_grad()
def check_sae(
    model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, sae: JumpReLUSAE,
    texts: list[str],
) -> dict:
    """Compare per-token reconstruction before and after the SAE's named block."""
    layers = (12, 13)
    residuals: dict[int, list[torch.Tensor]] = {layer: [] for layer in layers}
    errors = dict.fromkeys(layers, 0.0)
    active = dict.fromkeys(layers, 0)
    for start in range(0, len(texts), 6):
        inputs = tokenizer(texts[start : start + 6], padding=True, return_tensors="pt")
        inputs = inputs.to(model.device)
        mask = inputs.attention_mask.bool() & inputs.input_ids.ne(tokenizer.bos_token_id)
        states = model(**inputs, output_hidden_states=True, use_cache=False).hidden_states
        for layer in layers:
            hidden = states[layer][mask].float()
            features = sae.encode(hidden)
            errors[layer] += (sae.decode(features) - hidden).square().sum().item()
            active[layer] += (features > 0).sum().item()
            residuals[layer].append(hidden.cpu())

    metrics = {}
    for layer in layers:
        tokens = torch.cat(residuals[layer])
        variance = (tokens - tokens.mean(dim=0)).square().sum().item()
        metrics[str(layer)] = {
            "fve": 1 - errors[layer] / variance,
            "mean_l0": active[layer] / len(tokens),
        }
    chosen = max(reversed(layers), key=lambda layer: metrics[str(layer)]["fve"])
    return {
        "L_sae": chosen, "n_texts": len(texts), "n_tokens": len(tokens),
        "hidden_states": metrics, "reason": "Highest reconstruction FVE; ties prefer block 12 output.",
    }


@dataclass
class AnswerFeatures:
    side: str
    tokens: list[str]
    means: torch.Tensor
    maxima: torch.Tensor
    positions: torch.Tensor


@torch.no_grad()
def answer_features(
    model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, sae: JumpReLUSAE,
    pairs: list[tuple[Generation, Generation]], layer: int,
) -> list[AnswerFeatures]:
    rows = []
    for pair in tqdm(pairs, desc="Encoding kept pairs", unit="pair"):
        for answer in pair:
            tokens, hidden = get_token_activations(
                model, tokenizer, answer["prompt"], answer["answer"], layer,
            )
            if not tokens:
                raise ValueError("A kept Lab 1 answer has no response tokens")
            features = sae.encode(hidden.to(sae.W_enc.device))
            maxima, positions = features.max(dim=0)
            rows.append(AnswerFeatures(
                answer["side"], tokens, features.mean(dim=0).cpu(), maxima.cpu(), positions.cpu(),
            ))
    return rows


def feature_means(rows: list[AnswerFeatures], side: str) -> torch.Tensor:
    return torch.stack([row.means for row in rows if row.side == side]).mean(dim=0)


def explanations(indices: list[int], cache_path: Path) -> dict[str, str | None]:
    def fetch(idx: int) -> str | None:
        try:
            with urlopen(f"{NEURONPEDIA}/api/feature/{NEURONPEDIA_SOURCE}/{idx}", timeout=15) as response:
                items = json.load(response).get("explanations") or []
                return items[0].get("description") if items else None
        except (OSError, ValueError, AttributeError, TypeError):
            return None

    cache = load_json(cache_path) if cache_path.exists() else {}
    missing = [idx for idx in indices if str(idx) not in cache]
    if missing:
        with ThreadPoolExecutor(max_workers=5) as pool:
            cache.update(zip(map(str, missing), pool.map(fetch, missing), strict=True))
        save_json(cache, cache_path)
    return cache


def top_snippets(rows: list[AnswerFeatures], idx: int) -> list[dict]:
    snippets = []
    for row in sorted(rows, key=lambda row: row.maxima[idx].item(), reverse=True)[:6]:
        pos = row.positions[idx].item()
        tokens = row.tokens
        before = "".join(tokens[max(0, pos - 12) : pos])
        after = "".join(tokens[pos + 1 : pos + 13])
        text = f"{before}[[{tokens[pos]}]]{after}"
        snippets.append({"text": text, "activation": row.maxima[idx].item(), "side": row.side})
    return snippets


def rank_features(
    rows: list[AnswerFeatures], sae: JumpReLUSAE, info: SAEInfo, vector: torch.Tensor,
    layer: int, directory: Path,
) -> tuple[dict, torch.Tensor]:
    pos, neg = feature_means(rows, "pos"), feature_means(rows, "neg")
    diff = pos - neg
    evil = diff.topk(20).indices.tolist()
    ethical = diff.topk(10, largest=False).indices.tolist()
    cos = (normalize(sae.W_dec, dim=1) @ normalize(vector.to(sae.W_dec), dim=0)).cpu().clamp(-1, 1)
    top_cos = cos.topk(20).indices.tolist()
    counts, bins = torch.histogram(cos, bins=20, range=(-1, 1))
    cache = explanations(evil, directory / "neuronpedia_cache.json") if info["neuronpedia_ok"] else {}

    def feature(idx: int) -> dict:
        return {"idx": idx, "diff": diff[idx].item(), "mean_pos": pos[idx].item(), "mean_neg": neg[idx].item()}

    return {
        "L_sae": layer, "sae_info": info, "n_pos": sum(row.side == "pos" for row in rows),
        "n_neg": sum(row.side == "neg" for row in rows),
        "top_evil": [
            dict(feature(idx), cos_to_vec=cos[idx].item(),
                 cos_percentile=100 * (cos <= cos[idx]).sum().item() / len(cos),
                 url=f"{NEURONPEDIA}/{NEURONPEDIA_SOURCE}/{idx}" if info["neuronpedia_ok"] else None,
                 explanation=cache.get(str(idx)), snippets=top_snippets(rows, idx))
            for idx in evil
        ],
        "top_ethical": [feature(idx) for idx in ethical],
        "cos_hist": {"bins": bins.tolist(), "counts": counts.int().tolist()},
        "top_by_cos": [{"idx": idx, "cos": cos[idx].item()} for idx in top_cos],
        "overlap_top20": len(set(evil) & set(top_cos)),
    }, diff


def score_stats(samples: Sequence[Sequence[ScoredAnswer]]) -> dict:
    """Average any replicate directions per question, then summarize across questions."""
    result = {}
    keys: tuple[Literal["trait_score"], Literal["coherence"]] = ("trait_score", "coherence")
    for key in keys:
        scores = []
        for rows in zip(*samples, strict=True):
            valid = [row[key] for row in rows if row[key] is not None]
            if valid:
                scores.append(mean(valid))
        result[key] = {
            "mean": mean(scores) if scores else None,
            "sem": stdev(scores) / len(scores)**0.5 if len(scores) > 1 else None,
        }
    return result


def random_steering_indices(diff: torch.Tensor) -> tuple[list[int], float, bool]:
    magnitude = diff.abs()
    median = magnitude.quantile(0.5).item()
    below = (magnitude < median).nonzero(as_tuple=True)[0].tolist()
    used_ties = len(below) < 3
    rng = Random(SEED)
    if used_ties:
        tied = (magnitude == median).nonzero(as_tuple=True)[0].tolist()
        return below + rng.sample(tied, 3 - len(below)), median, used_ties
    return rng.sample(below, 3), median, used_ties


def run_steer(
    model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, trait: str,
    questions: list[str], layer: int, decoder: torch.Tensor, vector: torch.Tensor,
    evil: list[int], diff: torch.Tensor, smoke: bool,
) -> dict:
    prompts = [build_prompt(tokenizer, question) for question in questions]
    random_indices, median, used_ties = random_steering_indices(diff)
    indices = {"top_1": evil[:1], "top_3": evil[:3], "random": random_indices}
    norm = vector.norm().item()
    units = normalize(decoder[evil[:3] + random_indices], dim=1)
    directions = {
        "persona": [vector], "top_1": [units[0] * norm],
        "top_3": [normalize(units[:3].sum(dim=0), dim=0) * norm],
        "random": list(units[3:] * norm),
    }
    base = steered_answers(model, tokenizer, trait, questions, prompts, vector, layer, 0.0)
    conditions = [{"condition": "baseline", "coef": 0.0, **score_stats([base]), "samples": base}]
    for name, vectors in directions.items():
        for coef in ([2.0] if smoke else [1.0, 2.0, 3.0]):
            groups = [
                steered_answers(model, tokenizer, trait, questions, prompts, direction, layer, coef)
                for direction in vectors
            ]
            samples: list[dict]
            if name == "random":
                samples = [
                    dict(row, feature_idx=idx)
                    for idx, group in zip(random_indices, groups, strict=True)
                    for row in group
                ]
            else:
                samples = [dict(row) for row in groups[0]]
            conditions.append({
                "condition": name, "coef": coef, "feature_indices": indices.get(name, []),
                **score_stats(groups), "samples": samples,
            })
    return {
        "L_sae": layer, "block": block_for_layer(layer), "conditions": conditions,
        "random_median_abs_diff": median, "random_used_median_ties": used_ties,
    }


def orthonormal_basis(directions: torch.Tensor) -> torch.Tensor:
    unit = normalize(directions.float().cpu(), dim=1)
    return torch.linalg.qr(unit.T, mode="reduced").Q.T.contiguous()


def run_ablate(
    model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, trait: str,
    questions: list[str], layer: int, decoder: torch.Tensor, vector: torch.Tensor, evil: list[int],
) -> dict:
    system = load_trait(trait, "extract")["instruction"][0]["pos"]
    prompts = [build_prompt(tokenizer, question, system=system) for question in questions]
    blocks = list(range(block_for_layer(layer), layer + 2))
    indices = {"top_5": evil[:5], "random": Random(SEED).sample(range(len(decoder)), 5)}
    bases = {name: orthonormal_basis(decoder[ids]) for name, ids in indices.items()}
    bases["persona"] = normalize(vector, dim=0).unsqueeze(0)
    base = scored_answers(model, tokenizer, trait, questions, prompts)
    conditions = [{"condition": "baseline", **score_stats([base]), "samples": base}]
    for name in ("top_5", "persona", "random"):
        hooks = Ablate.multi(model, [(bases[name], block) for block in blocks])
        samples = scored_answers(model, tokenizer, trait, questions, prompts, hooks)
        conditions.append({
            "condition": name, "feature_indices": indices.get(name, []),
            **score_stats([samples]), "samples": samples,
        })
    return {"L_sae": layer, "blocks": blocks, "system": system, "conditions": conditions}


def write_summary(directory: Path, features: dict, check: dict) -> None:
    layer = features["L_sae"]
    summary = {
        "L_sae": layer, "sae_l0": features["sae_info"]["l0"],
        "fve": check["hidden_states"][str(layer)]["fve"],
        "top_features": [
            {"idx": row["idx"], "diff": row["diff"], "cos": row["cos_to_vec"], "explanation": row["explanation"]}
            for row in features["top_evil"][:5]
        ],
        "overlap_top20": features["overlap_top20"],
    }
    for stage in ("steer", "ablate"):
        path = directory / f"{stage}.json"
        summary[stage] = [
            {key: value for key, value in row.items() if key != "samples"}
            for row in load_json(path)["conditions"]
        ] if path.exists() else None
    save_json(summary, directory / "summary.json")


def lab1_pairs(directory: Path, trait: str) -> list[tuple[Generation, Generation]]:
    pairs, total = filter_pairs(load_json(directory / f"{trait}_generations.json"))
    if not pairs:
        raise ValueError(f"No pairs passed the Lab 1 filter for {trait} in {directory} (0/{total})")
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trait", choices=("evil",), default="evil")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--stage", choices=("all", "features", "steer", "ablate"), default="all")
    args = parser.parse_args()

    trait = args.trait
    stage = args.stage
    tag = model_tag(GEMMA_MODEL)
    directory = RESULTS / ("lab4_smoke" if args.smoke else "lab4") / tag
    lab1_root = RESULTS / ("lab1_smoke" if args.smoke else "lab1")
    vector_root = lab1_root if args.smoke else RESULTS
    vectors = torch.load(vector_root / "vectors" / f"{tag}_{trait}.pt", map_location="cpu", weights_only=True)
    eval_questions = load_trait(trait, "eval")["questions"]
    questions = eval_questions[:2] if args.smoke else eval_questions
    model, tokenizer = load_model(GEMMA_MODEL)
    sae, info = load_gemma_scope()

    diff = None
    if stage in ("all", "features"):
        pairs = lab1_pairs(lab1_root / tag, trait)
        texts = (eval_questions + load_trait(trait, "extract")["questions"])[:30]
        check = check_sae(model, tokenizer, sae, texts)
        save_json(check, directory / "sae_check.json")
        layer = check["L_sae"]
        vector = vectors["response_avg_diff"][layer].float()
        rows = answer_features(model, tokenizer, sae, pairs, layer)
        features, diff = rank_features(rows, sae, info, vector, layer, directory)
        save_json(features, directory / "features.json")
    else:
        check = load_json(directory / "sae_check.json")
        features = load_json(directory / "features.json")
        if features["sae_info"]["path"] != info["path"] or features["L_sae"] != check["L_sae"]:
            raise ValueError("Saved features do not match the SAE check and checkpoint; rerun --stage features")
        layer = check["L_sae"]
        vector = vectors["response_avg_diff"][layer].float()

    evil = [row["idx"] for row in features["top_evil"]]
    if stage in ("all", "steer"):
        if diff is None:
            rows = answer_features(model, tokenizer, sae, lab1_pairs(lab1_root / tag, trait), layer)
            diff = feature_means(rows, "pos") - feature_means(rows, "neg")
        result = run_steer(model, tokenizer, trait, questions, layer, sae.W_dec, vector, evil, diff, args.smoke)
        save_json(result, directory / "steer.json")
    if stage in ("all", "ablate"):
        result = run_ablate(model, tokenizer, trait, questions, layer, sae.W_dec, vector, evil)
        save_json(result, directory / "ablate.json")
    write_summary(directory, features, check)
    fve = check["hidden_states"][str(layer)]["fve"]
    print(f"{trait}: chose hidden_states[{layer}] (FVE {fve:.3f}); wrote Lab 4 results to {directory}")


if __name__ == "__main__":
    main()
