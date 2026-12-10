"""Extract hidden states for prompt and response tokens."""

import logging
from typing import NotRequired, TypedDict

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from common.models import hidden_size, num_layers

_log = logging.getLogger(__name__)


class Activations(TypedDict):
    response_avg: torch.Tensor
    prompt_last: torch.Tensor
    prompt_avg: torch.Tensor
    layers: NotRequired[list[int]]


@torch.no_grad()
def get_activations(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    prompts: list[str],
    responses: list[str],
    layers: list[int] | None = None,
    batch_size: int = 8,
) -> Activations:
    """Pool hidden states at the requested hidden-state indices."""
    texts = [prompt + response for prompt, response in zip(prompts, responses, strict=True)]
    selected = list(range(num_layers(model) + 1)) if layers is None else layers
    shape = (len(selected), len(texts), hidden_size(model))
    activations = Activations(
        response_avg=torch.empty(shape, dtype=torch.float32, device="cpu"),
        prompt_last=torch.empty(shape, dtype=torch.float32, device="cpu"),
        prompt_avg=torch.empty(shape, dtype=torch.float32, device="cpu"),
    )
    if layers is not None:
        activations["layers"] = layers

    empty_responses = 0
    padding_side = tokenizer.padding_side
    tokenizer.padding_side = "right"
    try:
        for start in range(0, len(texts), batch_size):
            batch = slice(start, start + batch_size)
            prompt_ids = tokenizer(prompts[batch], add_special_tokens=False).input_ids
            inputs = tokenizer(
                texts[batch], add_special_tokens=False, padding=True, return_tensors="pt"
            ).to(model.device)
            lengths = torch.tensor([len(ids) for ids in prompt_ids], device=model.device)
            if lengths.min().item() == 0:
                raise ValueError("Each formatted prompt must contain at least one token")
            lengths = lengths.minimum(inputs.attention_mask.sum(dim=1))
            positions = torch.arange(inputs.input_ids.shape[1], device=model.device)
            prompt_mask = positions < lengths[:, None]
            response_mask = ~prompt_mask & inputs.attention_mask.bool()
            empty = ~response_mask.any(dim=1)
            empty_responses += empty.sum().item()
            response_mask |= empty[:, None] & (positions == (lengths - 1)[:, None])
            masks = torch.stack((prompt_mask, response_mask), dim=1).float()
            weights = masks / masks.sum(dim=-1, keepdim=True)

            states = model(**inputs, output_hidden_states=True, use_cache=False).hidden_states
            rows = torch.arange(len(prompt_ids), device=model.device)
            for index, layer in enumerate(selected):
                hidden = states[layer].float()
                averages = torch.bmm(weights, hidden).cpu()
                activations["prompt_avg"][index, batch] = averages[:, 0]
                activations["response_avg"][index, batch] = averages[:, 1]
                activations["prompt_last"][index, batch] = hidden[rows, lengths - 1].cpu()
            del states
    finally:
        tokenizer.padding_side = padding_side
    if empty_responses:
        _log.warning("Used the last prompt token for %d empty responses", empty_responses)
    return activations


@torch.no_grad()
def get_token_activations(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    prompt: str,
    response: str,
    layer: int,
) -> tuple[list[str], torch.Tensor]:
    """Return response token strings and their hidden states at one layer."""
    prompt_len = len(tokenizer.encode(prompt, add_special_tokens=False))
    inputs = tokenizer(prompt + response, add_special_tokens=False, return_tensors="pt")
    ids = inputs.input_ids[0, prompt_len:].tolist()
    tokens = [
        token.replace("Ġ", " ").replace("▁", " ")
        for token in tokenizer.convert_ids_to_tokens(ids)
    ]
    states = model(
        **inputs.to(model.device), output_hidden_states=True, use_cache=False
    ).hidden_states
    return tokens, states[layer][0, prompt_len:].float().cpu()
