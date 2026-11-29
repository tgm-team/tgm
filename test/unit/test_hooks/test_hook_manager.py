import logging
from unittest.mock import patch

import pytest
import torch

from tgm import DGBatch, DGraph
from tgm.data import DGData
from tgm.exceptions import (
    BadEncoderProtocolError,
    BadHookProtocolError,
    UnresolvableHookDependenciesError,
)
from tgm.hooks import HookManager, StatefulHook, StatelessHook

LIST_HOOKS_PATH = 'tgm.hooks.hook_manager.list_hooks'


class MockHook(StatelessHook):
    _cls_produces = {'foo'}

    def __init__(self, id: str = None):
        super().__init__()
        self._id = id
        self.__post_init__()

    def __call__(self, dg: DGraph, batch: DGBatch) -> DGBatch:
        batch.edge_time *= 2
        return batch


class MockHookRequires(StatelessHook):
    _cls_requires = {'foo'}

    def __init__(self, id: str = None):
        super().__init__()
        self._id = id
        self.__post_init__()

    def __call__(self, dg: DGraph, batch: DGBatch) -> DGBatch:
        return batch


class MockHookRequiresWoof(StatelessHook):
    _cls_requires = {'foo_woof'}

    def __init__(self, id: str = None):
        super().__init__()
        self._id = id
        self.__post_init__()

    def __call__(self, dg: DGraph, batch: DGBatch) -> DGBatch:
        return batch


class MockHookWithState(StatefulHook):
    _STATE_ATTRIBUTES = ['_count', '_mapping']

    def __init__(self, id: str = None) -> None:
        super().__init__()
        self._id = id
        self.has_state = True
        self.x = 0
        self._count = 0
        self._mapping: dict = {}

    def __call__(self, dg: DGraph, batch: DGBatch) -> DGBatch:
        batch.edge_time *= 2
        return batch

    def reset_state(self) -> None:
        self.x = 1

    @property
    def state_dict(self) -> dict:
        return self._build_state(attributes=self._STATE_ATTRIBUTES)

    def load_state(self, state: dict) -> None:
        self._load_state_from_attributes(state, attributes=self._STATE_ATTRIBUTES)


# class ProducesFooHook(StatelessHook):
#     """Hook that produces 'foo'."""

#     _cls_produces = {"foo"}

#     def __call__(self, dg: DGraph, batch: DGBatch) -> DGBatch:
#         return batch


class DocumentedNeighbourHook(StatelessHook):
    """Hook whose docstring mentions 'neighbour'.

    This hook samples neighbours from the graph.
    """

    _cls_produces = {'sampled_nodes'}

    def __call__(self, dg: DGraph, batch: DGBatch) -> DGBatch:
        return batch


class ValidEncoder:
    """Minimal EncoderModule-compliant stub."""

    def __init__(self, requires):
        self.requires = set(requires)

    def __call__(self, batch: 'DGBatch', *args, **kwargs):
        return batch


class NotAnEncoder:
    """Does NOT implement the EncoderModule protocol."""


@pytest.fixture
def dg():
    edge_index = torch.IntTensor([[1, 10], [1, 11], [1, 12], [1, 13]])
    edge_timestamps = torch.LongTensor([1, 1, 2, 2])
    data = DGData.from_raw(edge_timestamps, edge_index)
    return DGraph(data)


def test_str():
    hm = HookManager(keys=['train', 'val'])
    assert isinstance(str(hm), str)

    hm.register_shared(MockHook())
    hm.register('train', MockHook())
    hm.register('train', MockHookWithState())
    hm.register('val', MockHook())
    assert isinstance(str(hm), str)


def test_bad_init_empty_keys():
    with pytest.raises(ValueError):
        _ = HookManager(keys=[])


def test_register():
    hm = HookManager(keys=['foo'])
    hook = MockHook()
    hm.register('foo', hook)

    assert len(hm.keys) == 1
    assert hook in hm._key_to_hooks['foo']
    assert len(hm._key_to_hooks['foo']) == 1


def test_register_multiple():
    hm = HookManager(keys=['train', 'val'])
    hm.register_shared(MockHook())
    hm.register('train', MockHook())
    hm.register('train', MockHookWithState())
    hm.register('val', MockHook())

    assert len(hm.keys) == 2
    assert len(hm._key_to_hooks['train']) == 2
    assert len(hm._key_to_hooks['val']) == 1


def test_register_shared():
    hm = HookManager(keys=['foo'])
    hook = MockHook()
    hm.register_shared(hook)
    assert hook in hm._shared_hooks
    assert len(hm._shared_hooks) == 1


def test_attempt_register_bad_key():
    hm = HookManager(keys=['train'])
    with pytest.raises(KeyError):
        hm.register('foo', MockHook())


def test_attempt_register_bad_hook():
    hm = HookManager(keys=['foo'])
    with pytest.raises(BadHookProtocolError):
        hm.register('foo', object())


def test_attempt_register_shared_bad_hook():
    hm = HookManager(keys=['foo'])
    with pytest.raises(BadHookProtocolError):
        hm.register_shared(object())


def test_attempt_regiser_while_active():
    hm = HookManager(keys=['train'])
    hook = MockHook()
    with hm.activate('train'):
        with pytest.raises(RuntimeError):
            hm.register('train', hook)


def test_attempt_register_shared_while_active():
    hm = HookManager(keys=['train'])
    hook = MockHook()
    with hm.activate('train'):
        with pytest.raises(RuntimeError):
            hm.register_shared(hook)


def test_resolve_hooks_all_hooks():
    h1 = MockHook()
    h2 = MockHookRequires()

    hm = HookManager(keys=['train', 'val'])
    hm.register('train', h2)
    hm.register('train', h1)
    hm.register('val', h2)
    hm.register('val', h1)

    hm.resolve_hooks()
    assert len(hm._key_to_hooks['train']) == 2
    assert len(hm._key_to_hooks['val']) == 2
    assert hm._key_to_hooks['train'].index(h1) < hm._key_to_hooks['train'].index(h2)
    assert hm._key_to_hooks['val'].index(h1) < hm._key_to_hooks['val'].index(h2)


def test_resolve_hooks_by_key():
    h1 = MockHook()
    h2 = MockHookRequires()

    hm = HookManager(keys=['train'])
    hm.register('train', h2)
    hm.register('train', h1)

    hm.resolve_hooks('train')
    assert len(hm._key_to_hooks['train']) == 2
    assert hm._key_to_hooks['train'].index(h1) < hm._key_to_hooks['train'].index(h2)


def test_resolve_hooks_no_solution_no_dag():
    h1 = MockHook()
    h2 = MockHook()
    h1._requires, h1._produces = {'x'}, {'y'}
    h2._requires, h2._produces = {'y'}, {'x'}

    # Cycle-like missing dependency
    hm = HookManager(keys=['train'])
    hm.register('train', h1)
    hm.register('train', h2)

    with pytest.raises(UnresolvableHookDependenciesError):
        hm.resolve_hooks('train')


def test_resolve_hooks_by_key_bad_key():
    hm = HookManager(keys=['train'])
    with pytest.raises(KeyError):
        hm.resolve_hooks('val')


def test_topo_sort_lazy_required(dg):
    h1 = MockHook()
    h2 = MockHookRequires()

    hm = HookManager(keys=['train'])
    hm.register('train', h2)
    hm.register('train', h1)

    # Topo sort should run lazily
    hm.set_active_hooks('train')
    hm.execute_active_hooks(dg, dg.materialize())


def test_topo_sort_lazy_no_solution_missing_requires(dg):
    h = MockHookRequires()

    hm = HookManager(keys=['train'])
    hm.register('train', h)
    hm.set_active_hooks('train')
    with pytest.raises(UnresolvableHookDependenciesError):
        hm.execute_active_hooks(dg, dg.materialize())


def test_topo_sort_cached(dg, monkeypatch):
    hm = HookManager(keys=['train'])

    h1, h2 = MockHook(), MockHook()
    h1._requires, h1._produces = set(), {'x'}
    h2._requires, h2._produces = {'x'}, {'y'}

    hm.register('train', h1)
    hm.register('train', h2)
    call_count = {'n': 0}

    def fake_topo_sort(hooks_list):
        call_count['n'] += 1
        return hooks_list

    monkeypatch.setattr(hm, '_topological_sort_hooks', fake_topo_sort)

    # First call should trigger topo sort
    hm.set_active_hooks('train')
    hm.execute_active_hooks(dg, dg.materialize())
    assert call_count['n'] == 1

    # Second call should reuse cached topo order
    hm.execute_active_hooks(dg, dg.materialize())
    assert call_count['n'] == 1


def test_topo_sort_cached_invalidated(dg, monkeypatch):
    hm = HookManager(keys=['train'])

    h1 = MockHook()
    h1._requires, h1._produces = set(), {'x'}

    hm.register('train', h1)
    call_count = {'n': 0}

    def fake_topo_sort(hooks_list):
        call_count['n'] += 1
        return hooks_list

    monkeypatch.setattr(hm, '_topological_sort_hooks', fake_topo_sort)

    # First execution: topo sort should run
    with hm.activate('train'):
        hm.execute_active_hooks(dg, dg.materialize())
    assert call_count['n'] == 1

    # Register a new hook to invalidate the dirty bit
    h2 = MockHookRequires()
    hm.register('train', h2)

    # Topo sort should run again
    with hm.activate('train'):
        hm.execute_active_hooks(dg, dg.materialize())
    assert call_count['n'] == 2


def test_topo_sort_no_solution_no_dag(dg):
    h1 = MockHook()
    h2 = MockHook()
    h1._requires, h1._produces = {'x'}, {'y'}
    h2._requires, h2._produces = {'y'}, {'x'}

    # Cycle-like missing dependency
    hm = HookManager(keys=['train'])
    hm.register('train', h1)
    hm.register('train', h2)

    hm.set_active_hooks('train')
    with pytest.raises(UnresolvableHookDependenciesError):
        hm.execute_active_hooks(dg, dg.materialize())


def test_set_active_key_bad_key():
    hm = HookManager(keys=['train'])
    with pytest.raises(KeyError):
        hm.set_active_hooks('val')


def execute_active_hooks_empty(dg):
    hm = HookManager(keys=['train'])
    batch = hm.execute_active_hooks(dg, dg.materialize())
    assert isinstance(batch, DGBatch)
    assert batch.edge_src.device == torch.device('cpu')


def test_execute_active_hooks_keyed(dg):
    hm = HookManager(keys=['train'])
    hook = MockHook()
    hm.register('train', hook)
    hm.set_active_hooks('train')
    exp_batch = dg.materialize()
    exp_batch.edge_time *= 2
    batch = hm.execute_active_hooks(dg, dg.materialize())
    assert batch == exp_batch


def test_execute_active_hooks_keyed_and_shared(dg):
    hm = HookManager(keys=['train'])
    hook_shared = MockHook()
    hook_keyed = MockHook()
    hm.register_shared(hook_shared)
    hm.register('train', hook_keyed)
    hm.set_active_hooks('train')
    assert len(hm._key_to_hooks['train']) == 1
    exp_batch = dg.materialize()
    exp_batch.edge_time *= 4
    batch = hm.execute_active_hooks(dg, dg.materialize())
    assert batch == exp_batch


def test_attempt_execute_without_active_hooks(dg):
    hm = HookManager(keys=['train'])
    with pytest.raises(RuntimeError):
        hm.execute_active_hooks(dg, dg.materialize())


def test_reset_state():
    hm = HookManager(keys=['foo'])
    h1 = MockHookWithState()
    assert h1.x == 0
    hm.register_shared(h1)
    hm.reset_state()
    assert h1.x == 1


def test_reset_state_by_key():
    hm = HookManager(keys=['train'])
    h1 = MockHookWithState()
    hm.register('train', h1)
    hm.reset_state('train')
    assert h1.x == 1


def test_attempt_reset_state_bad_key():
    hm = HookManager(keys=['train'])
    with pytest.raises(KeyError):
        hm.reset_state('val')


def test_activate_ctx():
    hm = HookManager(keys=['train', 'val'])
    hm.register('train', MockHook())
    hm.register('val', MockHook())
    with hm.activate('train'):
        assert hm._active_key == 'train'
        with hm.activate('val'):
            assert hm._active_key == 'val'

        assert hm._active_key == 'train'

    assert hm._active_key is None


def test_topo_sort_neg_before_nbr():
    mock_neg_hook, mock_nbr_hook = MockHook(), MockHook()
    mock_neg_hook._requires, mock_neg_hook._produces = set(), {'neg'}
    mock_nbr_hook._requires, mock_nbr_hook._produces = set(), {'nbr_nids'}

    # Register neg first in foo, nbr first in bar
    hm = HookManager(keys=['foo', 'bar'])
    hm.register('foo', mock_neg_hook)
    hm.register('foo', mock_nbr_hook)
    hm.register('bar', mock_nbr_hook)
    hm.register('bar', mock_neg_hook)

    hm.resolve_hooks()
    foo_hooks = hm._key_to_hooks['foo']
    bar_hooks = hm._key_to_hooks['bar']

    # Ensure negatives precede nbrs in both cases
    assert foo_hooks.index(mock_neg_hook) < foo_hooks.index(mock_nbr_hook)
    assert bar_hooks.index(mock_neg_hook) < bar_hooks.index(mock_nbr_hook)


def test_resolve_hooks_with_id_by_key():
    h1 = MockHook(id='woof')  # MockHook produces with _woof suffix
    h2 = MockHookRequiresWoof()

    hm = HookManager(keys=['train'])
    hm.register('train', h2)
    hm.register('train', h1)

    hm.resolve_hooks('train')
    assert len(hm._key_to_hooks['train']) == 2
    assert hm._key_to_hooks['train'].index(h1) < hm._key_to_hooks['train'].index(h2)


def test_validate_requirement_raises_bad_encoder_protocol_for_non_encoder():
    hm = HookManager(keys=['foo'])
    with pytest.raises(BadEncoderProtocolError):
        hm.validate_requirement(NotAnEncoder(), key='foo')


def test_validate_requirement_raises_for_unknown_key():
    hm = HookManager(keys=['foo'])
    encoder = ValidEncoder(set())
    with pytest.raises(KeyError):
        hm.validate_requirement(encoder, key='nonexistent')


def test_validate_requirement_passes_when_no_requirements():
    hm = HookManager(keys=['foo'])
    encoder = ValidEncoder(set())
    hm.validate_requirement(encoder, key='foo')


def test_validate_requirement_passes_with_matching_hook_under_key():
    hm = HookManager(keys=['train'])
    encoder = ValidEncoder({'foo'})
    hm.register('train', MockHook())
    hm.validate_requirement(encoder, key='train')


def test_validate_requirement_passes_with_shared_hook():
    hm = HookManager(keys=['train', 'val'])
    encoder = ValidEncoder({'foo'})
    hm.register_shared(MockHook())
    hm.validate_requirement(encoder, key='train')
    hm.validate_requirement(encoder, key='val')


def test_validate_requirement_passes_across_all_keys_when_key_is_none():
    hm = HookManager(keys=['train', 'val'])
    encoder = ValidEncoder({'foo'})
    hm.register('train', MockHook())
    hm.register('val', MockHook())
    hm.validate_requirement(encoder)


def test_validate_requirement_shared_hook_satisfies_all_keys_when_key_is_none():
    hm = HookManager(keys=['train', 'val'])
    encoder = ValidEncoder({'foo'})
    hm.register_shared(MockHook())
    hm.validate_requirement(encoder)


def test_validate_requirement_unresolved_requirement():
    hm = HookManager(keys=['train', 'val'])
    encoder = ValidEncoder({'foo'})
    hm.register('val', MockHook())
    with pytest.raises(
        UnresolvableHookDependenciesError, match='foo.*train|train.*foo'
    ):
        hm.validate_requirement(encoder, key='train')


def test_error_suggests_exact_match_hook():
    hm = HookManager(keys=['train', 'val'])
    encoder = ValidEncoder(requires=['foo'])
    with patch(LIST_HOOKS_PATH, return_value=[MockHook]):
        with pytest.raises(UnresolvableHookDependenciesError, match='MockHook'):
            hm.validate_requirement(encoder, key='train')


def test_error_suggests_close_match_for_typo():
    hm = HookManager(keys=['train', 'val'])
    encoder = ValidEncoder(requires=['foe'])
    with patch(LIST_HOOKS_PATH, return_value=[MockHook]):
        with pytest.raises(UnresolvableHookDependenciesError, match='foo'):
            hm.validate_requirement(encoder, key='train')


def test_error_suggests_doc_match():
    hm = HookManager(keys=['train', 'val'])
    encoder = ValidEncoder(requires=['neighbour'])
    with patch(LIST_HOOKS_PATH, return_value=[DocumentedNeighbourHook]):
        with pytest.raises(
            UnresolvableHookDependenciesError, match='DocumentedNeighbourHook'
        ):
            hm.validate_requirement(encoder, key='train')


def test_save_and_load_state(tmp_path):
    hm = HookManager(keys=['train', 'val'])
    shared = MockHookWithState(id='shared')
    train_hook = MockHookWithState(id='train')
    shared._count = 7
    shared._mapping = {'b': {3}}
    train_hook._count = 2
    hm.register_shared(shared)
    hm.register_shared(MockHook())
    hm.register('train', train_hook)
    hm.register('val', MockHook())
    hm.resolve_hooks()

    path = tmp_path / 'hooks.pt'
    hm.save_state(str(path))
    payload = torch.load(path, weights_only=False)
    assert set(payload['shared']) == {'MockHookWithState_shared'}
    assert set(payload['keys']['train']) == {'MockHookWithState_train'}
    assert payload['keys']['val'] == {}

    restored = HookManager(keys=['train', 'val'])
    restored_train = MockHookWithState(id='train')
    restored_shared = MockHookWithState(id='shared')
    restored.register('train', restored_train)
    restored.register_shared(restored_shared)
    restored.register_shared(MockHook())
    restored.register('val', MockHook())
    restored.load_state(str(path))

    assert restored_shared._count == 7
    assert restored_shared._mapping == {'b': {3}}
    assert restored_train._count == 2


def test_save_state_keeps_user_key_named_shared(tmp_path):
    hm = HookManager(keys=['shared'])
    hm.register_shared(MockHookWithState(id='s'))
    hm.register('shared', MockHookWithState(id='k'))

    path = tmp_path / 'hooks.pt'
    hm.save_state(str(path))
    payload = torch.load(path, weights_only=False)
    assert set(payload['shared']) == {'MockHookWithState_s'}
    assert set(payload['keys']['shared']) == {'MockHookWithState_k'}


def test_save_state_rejects_duplicate_stateful_names(tmp_path):
    hm = HookManager(keys=['train'])
    hm.register('train', MockHookWithState())
    hm.register('train', MockHookWithState())
    with pytest.raises(ValueError, match='unique'):
        hm.save_state(str(tmp_path / 'hooks.pt'))


def test_load_state_rejects_mismatched_hooks(tmp_path):
    hm = HookManager(keys=['train'])
    hm.register_shared(MockHookWithState(id='shared'))
    path = tmp_path / 'hooks.pt'
    hm.save_state(str(path))

    other = HookManager(keys=['train'])
    other.register_shared(MockHookWithState(id='other'))
    with pytest.raises(KeyError, match='shared hooks'):
        other.load_state(str(path))


def test_duplicate_stateful_hook_warns(caplog):
    hm = HookManager(keys=['train'])
    with caplog.at_level(logging.WARNING, logger='tgm.hooks.hook_manager'):
        hm.register_shared(MockHookWithState())
        hm.register_shared(MockHookWithState())
        hm.register('train', MockHookWithState(id='a'))
        hm.register('train', MockHookWithState(id='a'))
    assert 'already registered' in caplog.text
    assert "key 'train'" in caplog.text


def test_duplicate_stateless_hook_does_not_warn(caplog):
    hm = HookManager(keys=['train'])
    with caplog.at_level(logging.WARNING, logger='tgm.hooks.hook_manager'):
        hm.register_shared(MockHook())
        hm.register_shared(MockHook())
        hm.register('train', MockHook())
        hm.register('train', MockHook())
    assert 'already registered' not in caplog.text


def test_error_reports_no_match_for_completely_unknown_requirement():
    hm = HookManager(keys=['train', 'val'])
    encoder = ValidEncoder(requires=['completely_unknown'])
    with patch(LIST_HOOKS_PATH, return_value=[MockHook]):
        with pytest.raises(
            UnresolvableHookDependenciesError,
            match='Can not find any existing hooks',
        ):
            hm.validate_requirement(encoder, key='train')
