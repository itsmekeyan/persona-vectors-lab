"""Load models and inspect their decoder architecture."""

import torch
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from common.config import GEMMA_MODEL, MAIN_MODEL

_models: dict[
    tuple[str, torch.dtype, bool, int, str | None], tuple[PreTrainedModel, PreTrainedTokenizerBase]
] = {}


def get_device() -> torch.device:
    """Prefer MPS, then CUDA, then CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_model(
    name: str = MAIN_MODEL,
    dtype: torch.dtype | None = None,
    random_init: bool = False,
    seed: int = 0,
    *,
    cache: bool = True,
    attn_implementation: str | None = None,
) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """Load a model and tokenizer, bypassing the shared cache for in-place changes."""
    device = get_device()
    if name == GEMMA_MODEL:
        dtype = torch.bfloat16 if dtype is None else dtype
        attn_implementation = attn_implementation or "eager"
    if dtype is None:
        dtype = torch.float32 if device.type == "cpu" else torch.bfloat16
    key = name, dtype, random_init, seed, attn_implementation
    attention = {"attn_implementation": attn_implementation} if attn_implementation else {}
    if not cache or key not in _models:
        if random_init:
            config = AutoConfig.from_pretrained(name)
            torch.manual_seed(seed)
            model = AutoModelForCausalLM.from_config(config, dtype=dtype, **attention)
        else:
            model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype, **attention)
        tokenizer = AutoTokenizer.from_pretrained(name, padding_side="left")
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        loaded = model.to(device).eval(), tokenizer
        if not cache:
            return loaded
        _models[key] = loaded
    return _models[key]


def get_layers(model: PreTrainedModel) -> torch.nn.ModuleList:
    """Return the decoder blocks of a Qwen2 or Gemma2 model."""
    layers = getattr(getattr(model, "model", None), "layers", None)
    if not isinstance(layers, torch.nn.ModuleList):
        raise TypeError(f"{type(model).__name__} has no decoder ModuleList at model.model.layers")
    return layers


def num_layers(model: PreTrainedModel) -> int:
    """Return the number of decoder blocks."""
    config = model.config
    if not hasattr(config, "num_hidden_layers"):
        config = config.text_config
    return config.num_hidden_layers


def hidden_size(model: PreTrainedModel) -> int:
    """Return the width of a hidden state."""
    config = model.config
    if not hasattr(config, "hidden_size"):
        config = config.text_config
    return config.hidden_size
