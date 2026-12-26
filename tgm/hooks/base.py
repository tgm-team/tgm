from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, List, Protocol, Set, runtime_checkable

import numpy as np
import torch

from tgm import DGBatch, DGraph


@runtime_checkable
class DGHook(Protocol):
    r"""The behaviours to be executed on a DGraph before materializing."""

    has_state: bool

    @property
    def requires(self) -> Set[str]: ...

    @property
    def produces(self) -> Set[str]: ...

    def __call__(self, dg: DGraph, batch: DGBatch) -> DGBatch: ...


@runtime_checkable
class StatefulDGHook(DGHook, Protocol):
    r"""A `DGHook` that maintains internal state across calls."""

    def reset_state(self) -> None: ...

    @property
    def state_dict(self) -> dict[str, Any]: ...

    def load_state(self, state: dict[str, Any]) -> None: ...


@dataclass(eq=False)
class BaseDGHook(ABC):
    """Base class for hooks."""

    _cls_requires: Set[str] = field(default_factory=set, init=False, repr=False)
    _cls_produces: Set[str] = field(default_factory=set, init=False, repr=False)

    _requires: Set[str] = field(default_factory=set)
    _produces: Set[str] = field(default_factory=set)

    _id: str | None = None

    has_state: bool = False

    def __post_init__(self) -> None:
        self._requires.update(type(self).__dict__.get('_cls_requires', set()))
        self._produces.update(type(self).__dict__.get('_cls_produces', set()))

    @property
    def produces(self) -> Set[str]:
        if self._id is None:
            return self._produces
        else:
            return {f'{p}_{self._id}' for p in self._produces}

    @property
    def requires(self) -> Set[str]:
        return self._requires

    def __repr__(self) -> str:
        cls_name = self.__class__.__name__
        if self._id:
            cls_name = f'{cls_name}_{self._id}'
        return cls_name

    @abstractmethod
    def __call__(self, dg: DGraph, batch: DGBatch) -> DGBatch:
        raise NotImplementedError

    def add_batch_attribute(self, batch: DGBatch, name: str, value: Any) -> None:
        """Add a new attribute to provided batch.

        If `_id` is specified, the new attribute name will be appended with the given `id` as a suffix.
        """
        if self._id:
            name = f'{name}_{self._id}'
        setattr(batch, name, value)


class StatelessHook(BaseDGHook):
    """Base class for hooks without internal state."""

    has_state: bool = False


class StatefulHook(BaseDGHook):
    """Base class for hooks that maintain internal state."""

    has_state: bool = True

    @abstractmethod
    def reset_state(self) -> None:
        """Reset the hook's internal state."""

    @property
    @abstractmethod
    def state_dict(self) -> dict[str, Any]:
        """Snapshot of the hook's internal state.

        Tensors are detached and cloned to CPU, and containers (dict, set, list, tuple,
        numpy array) are deep-copied, so the snapshot is independent of the live hook.

        Returns:
            dict[str, Any]: Mapping from state attribute name to its copied value.
        """

    @abstractmethod
    def load_state(self, state: dict[str, Any]) -> None:
        """Restore the hook's internal state from a snapshot produced by `state_dict`.

        Tensors are moved to the device the hook currently uses. The hook must be
        constructed with the same configuration (e.g. `num_nodes`) as the one that
        produced the snapshot.

        Args:
            state (dict[str, Any]): Snapshot previously returned by `state_dict`.

        Raises:
            KeyError: If `state` is missing an attribute required by the hook.
        """

    def _build_state(self, attributes: List[str]) -> dict[str, Any]:
        def _materialize_value(value: Any) -> Any:
            if isinstance(value, torch.Tensor):
                return value.detach().cpu().clone()
            if isinstance(value, np.ndarray):
                return value.copy()
            if isinstance(value, dict):
                return {k: _materialize_value(v) for k, v in value.items()}
            if isinstance(value, set):
                return {_materialize_value(v) for v in value}
            if isinstance(value, tuple):
                return tuple(_materialize_value(v) for v in value)
            if isinstance(value, list):
                return [_materialize_value(v) for v in value]
            return value

        state = {}
        for attr in attributes:
            value = getattr(self, attr)
            state[attr] = _materialize_value(value)
        return state

    def _load_state_from_attributes(
        self, state: dict[str, Any], attributes: List[str]
    ) -> None:
        def _read_state_value(value: Any, device: torch.device) -> Any:
            if isinstance(value, torch.Tensor):
                return value.detach().to(device).clone()
            if isinstance(value, np.ndarray):
                return value.copy()
            if isinstance(value, dict):
                return {k: _read_state_value(v, device) for k, v in value.items()}
            if isinstance(value, set):
                return {_read_state_value(v, device) for v in value}
            if isinstance(value, tuple):
                return tuple(_read_state_value(v, device) for v in value)
            if isinstance(value, list):
                return [_read_state_value(v, device) for v in value]
            return value

        missing = [attr for attr in attributes if attr not in state]
        if missing:
            raise KeyError(
                f'Invalid state for {self!r}: missing attributes {missing} in saved state'
            )

        for attr in attributes:
            current = getattr(self, attr, None)
            if isinstance(current, torch.Tensor):
                device = current.device
            else:
                device = getattr(self, '_device', torch.device('cpu'))
            setattr(self, attr, _read_state_value(state[attr], device))


@dataclass(eq=False)
class SeedableHook(BaseDGHook):
    """Base class for hooks that can take additional attributes.

    Example hooks that are `seedable`: `DeduplicationHook` which finds set of unique nodes ID on `seed_keys` beyond `src` and `dst`.
    `SeedableHook` are compatible with both `StatelessHook` and `StatefulHook`.
    """

    seed_keys: List[str] | None = field(default_factory=list)

    def __post_init__(self) -> None:
        super().__post_init__()
        self._requires.update(self.seed_keys if self.seed_keys else [])
