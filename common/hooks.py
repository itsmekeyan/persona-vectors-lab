"""Temporary changes to decoder block outputs."""

from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from types import TracebackType
from typing import Self

import torch
from transformers import PreTrainedModel

from common.models import get_layers


def block_for_layer(L: int) -> int:
    """Map a hidden-state index to its decoder block index."""
    return L - 1


class _BlockHook:
    def __init__(
        self,
        model: PreTrainedModel,
        block_idx: int,
        transform: Callable[[torch.Tensor], torch.Tensor],
    ) -> None:
        self._block = get_layers(model)[block_idx]
        self._transform = transform
        self._handles: list[torch.utils.hooks.RemovableHandle] = []

    def _hook(
        self, module: torch.nn.Module, inputs: tuple, output: torch.Tensor | tuple
    ) -> torch.Tensor | tuple:
        if isinstance(output, tuple):
            return (self._transform(output[0]), *output[1:])
        return self._transform(output)

    def __enter__(self) -> Self:
        # Transformers can record hidden states through its own forward hook.
        self._handles.append(self._block.register_forward_hook(self._hook, prepend=True))
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self._handles.pop().remove()


class Steer(_BlockHook):
    """Add coeff * vector to a block's output at every position."""

    def __init__(
        self, model: PreTrainedModel, vector: torch.Tensor, coeff: float, block_idx: int
    ) -> None:
        parameter = next(model.parameters())
        offset = coeff * vector.to(parameter)
        super().__init__(model, block_idx, lambda hidden: hidden + offset)

    @classmethod
    @contextmanager
    def multi(
        cls, model: PreTrainedModel, items: list[tuple[torch.Tensor, float, int]]
    ) -> Iterator[None]:
        """Apply all steering hooks for the duration of the context."""
        with ExitStack() as stack:
            for vector, coeff, block_idx in reversed(items):
                stack.enter_context(cls(model, vector, coeff, block_idx))
            yield


class Ablate(_BlockHook):
    """Project a direction or an orthonormal row basis out of a block's output."""

    def __init__(self, model: PreTrainedModel, direction: torch.Tensor, block_idx: int) -> None:
        parameter = next(model.parameters())
        if direction.ndim == 1:
            unit = torch.nn.functional.normalize(direction.float(), dim=0).to(parameter)

            def project_out(hidden: torch.Tensor) -> torch.Tensor:
                return hidden - (hidden * unit).sum(dim=-1, keepdim=True) * unit
        else:
            basis = direction.to(device=parameter.device, dtype=torch.float32)

            def project_out(hidden: torch.Tensor) -> torch.Tensor:
                residual = hidden.float()
                return (residual - (residual @ basis.T) @ basis).to(hidden.dtype)

        super().__init__(model, block_idx, project_out)

    @classmethod
    @contextmanager
    def multi(
        cls, model: PreTrainedModel, items: list[tuple[torch.Tensor, int]]
    ) -> Iterator[None]:
        """Apply all ablation hooks for the duration of the context."""
        with ExitStack() as stack:
            for direction, block_idx in reversed(items):
                stack.enter_context(cls(model, direction, block_idx))
            yield
