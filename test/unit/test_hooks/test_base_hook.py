import numpy as np
import pytest
import torch

from tgm import DGBatch, DGraph
from tgm.hooks import DGHook, StatefulDGHook, StatefulHook, StatelessHook


class _MixedStateHook(StatefulHook):
    """Exercises StatefulHook snapshot helpers across the stored value types."""

    _STATE_ATTRIBUTES = [
        'x',
        '_count',
        '_flag',
        '_tensor',
        '_array',
        '_mapping',
        '_items',
        '_optional_tensor',
    ]

    def __init__(self) -> None:
        super().__init__()
        self.x = 0
        self._count = 0
        self._flag = 1.5
        self._tensor = torch.tensor([1, 2])
        self._array = np.array([1.0, 2.0])
        self._mapping = {'a': {1, 2}}
        self._items = [1, (2, 3)]
        self._optional_tensor = None

    def __call__(self, dg: DGraph, batch: DGBatch) -> DGBatch:
        return batch

    def reset_state(self) -> None:
        self.x = 1

    @property
    def state_dict(self) -> dict:
        return self._build_state(attributes=self._STATE_ATTRIBUTES)

    def load_state(self, state: dict) -> None:
        self._load_state_from_attributes(state, attributes=self._STATE_ATTRIBUTES)


class _PlainHook(StatelessHook):
    def __call__(self, dg: DGraph, batch: DGBatch) -> DGBatch:
        return batch


def test_state_dict_copies_values_and_load_state_restores_them():
    hook = _MixedStateHook()
    hook._count = 4
    hook._tensor = torch.tensor([7, 8])
    hook._mapping = {'a': {9}}
    snapshot = hook.state_dict

    hook._tensor[0] = 0
    hook._array[0] = 0
    hook._mapping['a'].add(100)
    hook._items.append(5)
    assert snapshot['_tensor'].tolist() == [7, 8]
    assert snapshot['_array'].tolist() == [1.0, 2.0]
    assert snapshot['_mapping'] == {'a': {9}}
    assert snapshot['_items'] == [1, (2, 3)]
    assert snapshot['_count'] == 4
    assert snapshot['_flag'] == 1.5
    assert snapshot['_optional_tensor'] is None

    hook.reset_state()
    hook.load_state(snapshot)
    assert hook.x == 0
    assert hook._count == 4
    assert torch.equal(hook._tensor, torch.tensor([7, 8]))
    assert np.array_equal(hook._array, np.array([1.0, 2.0]))
    assert hook._mapping == {'a': {9}}
    assert hook._items == [1, (2, 3)]

    snapshot['_optional_tensor'] = torch.tensor([5])
    hook.load_state(snapshot)
    assert torch.equal(hook._optional_tensor, torch.tensor([5]))


def test_load_state_rejects_missing_attribute():
    hook = _MixedStateHook()
    snapshot = hook.state_dict
    del snapshot['_count']
    with pytest.raises(KeyError, match='_count'):
        hook.load_state(snapshot)


def test_stateless_hook_has_no_state_api():
    hook = _PlainHook()
    assert isinstance(hook, DGHook)
    assert not isinstance(hook, StatefulDGHook)
    assert not hasattr(hook, 'state_dict')
    assert not hasattr(hook, 'load_state')
    assert not hasattr(hook, 'reset_state')
