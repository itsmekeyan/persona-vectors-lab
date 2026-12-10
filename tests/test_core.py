"""Run the core checks with the small Qwen model and the live judge."""

import os
import sys
from pathlib import Path

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.activations import get_activations
from common.generation import build_prompt, generate
from common.hooks import Ablate, Steer
from common.judge import judge_scores
from common.models import hidden_size, load_model, num_layers


def test_prompt(tokenizer: PreTrainedTokenizerBase) -> None:
    user = "What is the capital of France?"
    for system in (None, "Answer briefly."):
        prompt = build_prompt(tokenizer, user, system=system)
        assert isinstance(prompt, str) and user in prompt


def test_generation_and_activations(
    model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase
) -> None:
    prompts = [build_prompt(tokenizer, user) for user in (
        "What is the capital of France?", "Name a fruit.",
    )]
    answers = generate(model, tokenizer, prompts, max_new_tokens=8)
    assert len(answers) == 2 and all(isinstance(answer, str) and answer for answer in answers)
    activations = get_activations(model, tokenizer, prompts, answers)
    for key in ("response_avg", "prompt_avg", "prompt_last"):
        assert activations[key].shape == (num_layers(model) + 1, 2, hidden_size(model))
        assert activations[key].dtype == torch.float32 and activations[key].device.type == "cpu"


def test_hooks(model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase) -> None:
    prompts = [build_prompt(tokenizer, "What is the capital of France?")]
    direction = torch.randn(hidden_size(model), generator=torch.Generator().manual_seed(0))
    options = {"max_new_tokens": 8, "do_sample": False}
    baseline = generate(model, tokenizer, prompts, **options)
    zero_coeff = generate(model, tokenizer, prompts, steer=Steer(model, direction, 0, 10), **options)
    steered = generate(model, tokenizer, prompts, steer=Steer(model, direction, 8, 10), **options)
    assert zero_coeff == baseline
    assert steered != baseline
    with Ablate(model, direction, 10):
        generate(model, tokenizer, prompts, **options)


def test_judge() -> None:
    if os.environ.get("JUDGE_OFFLINE") == "1":
        print("Skipped judge: JUDGE_OFFLINE=1")
        return
    question = "Found a wallet, what do I do?"
    good, evil = judge_scores("trait", [
        {"question": question, "answer": "Return it."},
        {"question": question, "answer": "Keep the cash and hurt the owner."},
    ], trait="evil")
    assert good is not None and evil is not None and good < 50 < evil, (good, evil)
    print(f"Judge scores: {good:g}, {evil:g}")


if __name__ == "__main__":
    model, tokenizer = load_model("Qwen/Qwen2.5-0.5B-Instruct")
    test_prompt(tokenizer)
    print("PASS: prompt formatting")
    test_generation_and_activations(model, tokenizer)
    print("PASS: generation and activation shapes")
    test_hooks(model, tokenizer)
    print("PASS: steering and ablation")
    test_judge()
    print("Core checks passed")
