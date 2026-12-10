"""Chat prompt formatting and batched generation."""

from contextlib import AbstractContextManager, nullcontext

import torch
from jinja2 import TemplateError
from tqdm import tqdm
from transformers import PreTrainedModel, PreTrainedTokenizerBase


def build_prompt(
    tokenizer: PreTrainedTokenizerBase, user: str, system: str | None = None
) -> str:
    """Format a chat, folding the system text into the user turn if necessary."""
    options = {"tokenize": False, "add_generation_prompt": True}
    if system is not None:
        try:
            return tokenizer.apply_chat_template(
                [{"role": "system", "content": system}, {"role": "user", "content": user}],
                **options,
            )
        except (TemplateError, ValueError):
            user = f"{system}\n\n{user}"
    return tokenizer.apply_chat_template([{"role": "user", "content": user}], **options)


@torch.no_grad()
def generate(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    prompts: list[str],
    max_new_tokens: int = 200,
    temperature: float = 0.8,
    top_p: float = 1.0,
    batch_size: int = 16,
    seed: int = 0,
    do_sample: bool = True,
    steer: AbstractContextManager | None = None,
) -> list[str]:
    """Generate a continuation for each formatted prompt."""
    answers = []
    sampling = {"temperature": temperature, "top_p": top_p} if do_sample else {}
    padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    try:
        with steer if steer is not None else nullcontext():
            for batch_index, start in enumerate(
                tqdm(range(0, len(prompts), batch_size), desc="Generating", unit="batch")
            ):
                inputs = tokenizer(
                    prompts[start : start + batch_size],
                    add_special_tokens=False,
                    padding=True,
                    return_tensors="pt",
                ).to(model.device)
                torch.manual_seed(seed + batch_index)
                tokens = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=do_sample,
                    pad_token_id=tokenizer.pad_token_id,
                    **sampling,
                )
                new_tokens = tokens[:, inputs.input_ids.shape[1] :]
                answers.extend(
                    text.strip()
                    for text in tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
                )
    finally:
        tokenizer.padding_side = padding_side
    return answers
