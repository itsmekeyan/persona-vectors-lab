"""Load and apply Gemma Scope JumpReLU sparse autoencoders."""

from pathlib import Path
from typing import TypedDict
from urllib.request import urlopen

import numpy as np
import torch
import yaml
from huggingface_hub import hf_hub_download, list_repo_files

from common.models import get_device

REPO = "google/gemma-scope-2b-pt-res"
REGISTRIES = (
    "https://raw.githubusercontent.com/decoderesearch/SAELens/main/sae_lens/pretrained_saes.yaml",
    "https://raw.githubusercontent.com/jbloomAus/SAELens/main/sae_lens/pretrained_saes.yaml",
)


class SAEInfo(TypedDict):
    repo: str
    path: str
    l0: int
    canonical: bool
    neuronpedia_ok: bool


class JumpReLUSAE:
    """A pretrained JumpReLU encoder and decoder."""

    def __init__(self, path: str | Path, device: torch.device) -> None:
        with np.load(path) as params:
            self.W_enc, self.W_dec, self.b_enc, self.b_dec, self.threshold = (
                torch.from_numpy(params[key]).to(device=device, dtype=torch.float32)
                for key in ("W_enc", "W_dec", "b_enc", "b_dec", "threshold")
            )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        pre = x @ self.W_enc + self.b_enc
        return pre * (pre > self.threshold)

    def decode(self, features: torch.Tensor) -> torch.Tensor:
        return features @ self.W_dec + self.b_dec


def _canonical_path(prefix: str) -> str | None:
    for url in REGISTRIES:
        try:
            with urlopen(url, timeout=15) as response:
                registry = yaml.safe_load(response)
        except (OSError, yaml.YAMLError):
            continue
        if not isinstance(registry, dict):
            continue
        release = registry.get("gemma-scope-2b-pt-res-canonical", {})
        for entry in release.get("saes", []):
            if entry["id"] == f"{prefix}/canonical":
                return f"{entry['path']}/params.npz"
    return None


def _l0(path: str) -> int:
    return int(Path(path).parent.name.removeprefix("average_l0_"))


def load_gemma_scope(layer: int = 12, width: str = "16k") -> tuple[JumpReLUSAE, SAEInfo]:
    """Load the canonical residual SAE, or the closest available L0 to 82."""
    prefix = f"layer_{layer}/width_{width}"
    path = _canonical_path(prefix)
    canonical = path is not None
    if path is None:
        candidates = [
            file for file in list_repo_files(REPO)
            if file.startswith(f"{prefix}/average_l0_") and file.endswith("/params.npz")
        ]
        if not candidates:
            raise FileNotFoundError(f"No Gemma Scope SAE found in {REPO}/{prefix}")
        path = min(candidates, key=lambda file: (abs(_l0(file) - 82), _l0(file)))
    sae = JumpReLUSAE(hf_hub_download(REPO, path), get_device())
    return sae, SAEInfo(
        repo=REPO, path=path, l0=_l0(path), canonical=canonical, neuronpedia_ok=canonical,
    )
