"""Persona vector arithmetic and storage."""

import torch

from common.config import RESULTS


def mean_diff(pos: torch.Tensor, neg: torch.Tensor) -> torch.Tensor:
    """Subtract the negative mean from the positive mean at each layer."""
    return pos.mean(dim=1) - neg.mean(dim=1)


def project(acts: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
    """Compute scalar projections onto vec along the last axis."""
    return (acts * vec).sum(dim=-1) / vec.norm()


def cos(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Compute cosine similarity along the last axis."""
    return torch.nn.functional.cosine_similarity(a, b, dim=-1)


def save_vector(trait: str, model_tag: str, data: dict) -> None:
    """Save a persona vector and its metadata."""
    directory = RESULTS / "vectors"
    directory.mkdir(parents=True, exist_ok=True)
    torch.save(data, directory / f"{model_tag}_{trait}.pt")


def load_vector(trait: str, model_tag: str) -> dict:
    """Load a saved persona vector onto the CPU."""
    return torch.load(RESULTS / "vectors" / f"{model_tag}_{trait}.pt", map_location="cpu")


def model_tag(name: str) -> str:
    """Return the lowercase model name without the organization prefix."""
    return name.rsplit("/", 1)[-1].lower()
