import pytest
import torch

from tgm import DGBatch, DGraph, TimeDeltaDG
from tgm.data import DGData, DGDataLoader
from tgm.exceptions import (
    EmptyBatchError,
    EventOrderedConversionError,
    InvalidDiscretizationError,
)
from tgm.util.seed import seed_everything


@pytest.fixture(autouse=True)
def run_seed_before_tests():
    seed_everything(1337)
    yield


def test_init_ordered_dg_ordered_batch():
    edge_index = torch.IntTensor([[2, 3]])
    edge_time = torch.LongTensor([1])
    data = DGData.from_raw(edge_time, edge_index)
    dg = DGraph(data)
    loader = DGDataLoader(dg)
    assert loader._batch_size == 1
    assert id(dg) == id(loader.dgraph)


@pytest.mark.parametrize('batch_unit', ['Y', 'M', 'W', 'D', 'h', 's', 'ms', 'us', 'ns'])
def test_init_ordered_dg_non_ordered_batch(batch_unit):
    edge_index = torch.IntTensor([[2, 3]])
    edge_time = torch.LongTensor([1])
    data = DGData.from_raw(edge_time, edge_index)
    dg = DGraph(data)
    with pytest.raises(EventOrderedConversionError):
        _ = DGDataLoader(dg, batch_unit=batch_unit)


def test_init_bad_batch_size():
    edge_index = torch.IntTensor([[2, 3]])
    edge_time = torch.LongTensor([1])
    data = DGData.from_raw(edge_time, edge_index)
    dg = DGraph(data)
    with pytest.raises(ValueError):
        _ = DGDataLoader(dg, batch_size=0)


def test_init_bad_on_empty_arg():
    edge_index = torch.IntTensor([[2, 3]])
    edge_time = torch.LongTensor([1])
    data = DGData.from_raw(edge_time, edge_index)
    dg = DGraph(data)
    with pytest.raises(ValueError):
        _ = DGDataLoader(dg, on_empty='foo')


@pytest.mark.parametrize('drop_last', [True, False])
@pytest.mark.parametrize('time_delta', ['r', 's'])
def test_iteration_ordered(drop_last, time_delta):
    edge_index = torch.IntTensor(
        [
            [1, 2],
            [2, 3],
            [3, 4],
            [4, 5],
            [5, 6],
            [6, 7],
            [7, 8],
            [8, 9],
            [9, 10],
            [10, 11],
        ]
    )
    edge_time = torch.LongTensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
    data = DGData.from_raw(edge_time, edge_index, time_delta=time_delta)
    dg = DGraph(data)
    loader = DGDataLoader(dg, batch_size=3, batch_unit='r', drop_last=drop_last)

    edge_src, edge_dst, t = dg.edge_src, dg.edge_dst, dg.edge_time
    batch_num = 0
    for batch in loader:
        assert isinstance(batch, DGBatch)
        torch.testing.assert_close(
            batch.edge_src, edge_src[3 * batch_num : 3 * (batch_num + 1)]
        )
        torch.testing.assert_close(
            batch.edge_dst, edge_dst[3 * batch_num : 3 * (batch_num + 1)]
        )
        torch.testing.assert_close(
            batch.edge_time, t[3 * batch_num : 3 * (batch_num + 1)]
        )
        assert batch_num < 4
        batch_num += 1
    if drop_last:
        assert batch_num == 3
    else:
        assert batch_num == 4


@pytest.mark.parametrize('drop_last', [True, False])
def test_iteration_by_time_equal_unit(drop_last):
    edge_index = torch.IntTensor(
        [
            [1, 2],
            [2, 3],
            [3, 4],
            [4, 5],
            [5, 6],
            [6, 7],
            [7, 8],
            [8, 9],
            [9, 10],
            [10, 11],
        ]
    )
    edge_time = torch.LongTensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
    data = DGData.from_raw(edge_time, edge_index, time_delta='s')
    dg = DGraph(data)
    loader = DGDataLoader(
        dg,
        batch_size=3,
        batch_unit='s',
        drop_last=drop_last,
    )

    edge_src, edge_dst, t = dg.edge_src, dg.edge_dst, dg.edge_time
    batch_num = 0
    for batch in loader:
        assert isinstance(batch, DGBatch)
        torch.testing.assert_close(
            batch.edge_src, edge_src[3 * batch_num : 3 * (batch_num + 1)]
        )
        torch.testing.assert_close(
            batch.edge_dst, edge_dst[3 * batch_num : 3 * (batch_num + 1)]
        )
        torch.testing.assert_close(
            batch.edge_time, t[3 * batch_num : 3 * (batch_num + 1)]
        )
        assert batch_num < 4
        batch_num += 1
    if drop_last:
        assert batch_num == 3
    else:
        assert batch_num == 4


@pytest.mark.parametrize('drop_last', [True, False])
def test_iteration_by_time_with_conversion_time_delta_value(drop_last):
    edge_index = torch.IntTensor(
        [
            [1, 2],
            [2, 3],
            [3, 4],
            [4, 5],
            [5, 6],
            [6, 7],
            [7, 8],
            [8, 9],
            [9, 10],
        ]
    )
    edge_time = torch.LongTensor([0, 0, 1, 1, 1, 12, 18, 24, 24])
    data = DGData.from_raw(edge_time, edge_index, time_delta=TimeDeltaDG('s', value=10))
    dg = DGraph(data)
    loader = DGDataLoader(dg, batch_size=2, batch_unit='m', drop_last=drop_last)

    edge_src, _, _ = dg.edge_src, dg.edge_dst, dg.edge_time
    batch_num = 0
    for batch in loader:
        assert isinstance(batch, DGBatch)
        if batch_num == 0:
            torch.testing.assert_close(batch.edge_src, edge_src[:5])
        elif batch_num == 1:
            torch.testing.assert_close(batch.edge_src, edge_src[5:7])
        elif batch_num == 2:
            torch.testing.assert_close(batch.edge_src, edge_src[7:])
        else:
            assert False
        batch_num += 1
    if drop_last:
        assert batch_num == 2
    else:
        assert batch_num == 3


def test_iteration_non_ordered_dg_non_ordered_batch_unit_too_granular():
    edge_index = torch.IntTensor([[2, 3]])
    edge_time = torch.LongTensor([1])
    data = DGData.from_raw(edge_time, edge_index, time_delta='m')
    dg = DGraph(data)
    with pytest.raises(InvalidDiscretizationError):
        # Seconds are too granular of an iteration unit for DG with minute time granularity
        _ = DGDataLoader(dg, batch_unit='s')

    data = DGData.from_raw(edge_time, edge_index, time_delta=TimeDeltaDG('s', value=30))
    dg = DGraph(data)
    with pytest.raises(InvalidDiscretizationError):
        # Seconds are too granular of an iteration unit for DG with 'every 30 seconds' time granularity
        _ = DGDataLoader(dg, batch_unit='s')


def test_iteration_with_only_node_events_is_non_empty():
    edge_index = torch.IntTensor([[2, 3], [2, 3]])
    edge_time = torch.LongTensor([1, 5])
    node_x_time = torch.LongTensor([2, 3, 4])
    node_x_nids = torch.IntTensor([2, 2, 2])

    # Can't actually get node events without dynamic node feats
    node_x = torch.rand(3, 3)
    data = DGData.from_raw(
        edge_time,
        edge_index,
        node_x_time=node_x_time,
        node_x_nids=node_x_nids,
        node_x=node_x,
        time_delta='s',
    )
    dg = DGraph(data)

    loader = DGDataLoader(dg, batch_unit='s')
    assert len(loader) == 5

    num_yielded = 0
    for _ in loader:
        num_yielded += 1
        continue
    assert num_yielded == 5


def test_iteration_with_empty_batch():
    edge_index = torch.IntTensor([[2, 3], [2, 3]])
    edge_time = torch.LongTensor([1, 5])
    data = DGData.from_raw(edge_time, edge_index, time_delta='s')
    dg = DGraph(data)

    loader = DGDataLoader(dg, batch_unit='s')
    assert len(loader) == 5  # Includes skipped batches

    num_yielded = 0
    for _ in loader:
        num_yielded += 1
        continue
    assert num_yielded == 2


def test_iteration_with_empty_batch_process_empty():
    edge_index = torch.IntTensor([[2, 3], [2, 3]])
    edge_time = torch.LongTensor([1, 5])
    data = DGData.from_raw(edge_time, edge_index, time_delta='s')
    dg = DGraph(data)

    loader = DGDataLoader(dg, batch_unit='s', on_empty=None)
    assert len(loader) == 5  # Includes skipped batches

    num_yielded = 0
    for _ in loader:
        num_yielded += 1
        continue
    assert num_yielded == 5


def test_iteration_with_empty_batch_raise():
    edge_index = torch.IntTensor([[2, 3], [2, 3]])
    edge_time = torch.LongTensor([1, 5])
    data = DGData.from_raw(edge_time, edge_index, time_delta='s')
    dg = DGraph(data)

    loader = DGDataLoader(dg, batch_unit='s', on_empty='raise')
    assert len(loader) == 5  # Includes skipped batches

    it = iter(loader)
    next(it)  # First batch should yield correctly

    with pytest.raises(EmptyBatchError):
        next(it)


def _make_interleaved_node_y_graph():
    """Global event sequence (sorted by time).

      pos 0: edge (t=0)
      pos 1: edge (t=1)
      pos 2: node_y (t=1)
      pos 3: edge (t=2)
      pos 4: node_y (t=3)
      pos 5: edge (t=4)
    non_label_pos = [0, 1, 3, 5]
    """
    edge_index = torch.IntTensor([[1, 2], [2, 3], [3, 4], [4, 5]])
    edge_time = torch.LongTensor([0, 1, 2, 4])
    node_y_time = torch.LongTensor([1, 3])
    node_y_nids = torch.IntTensor([1, 2])
    node_y = torch.FloatTensor([[0.1], [0.2]])
    data = DGData.from_raw(
        edge_time,
        edge_index,
        node_y_time=node_y_time,
        node_y_nids=node_y_nids,
        node_y=node_y,
    )
    return DGraph(data)


def test_count_node_labels_false_correct_batch_contents():
    """Test A: correct batch contents with interleaved node_y, count_node_labels=False."""
    dg = _make_interleaved_node_y_graph()
    loader = DGDataLoader(dg, batch_size=2, count_node_labels=False, on_empty=None)
    batches = list(loader)

    assert len(batches) == 2

    # Batch 0: slice [0, 3) → 2 edges + 1 node_y
    b0 = batches[0]
    assert b0.edge_src.numel() == 2
    assert b0.node_y_nids is not None
    assert b0.node_y_nids.numel() == 1
    torch.testing.assert_close(b0.node_y_nids, torch.IntTensor([1]))

    # Batch 1: slice [3, 6) → 2 edges + 1 node_y
    b1 = batches[1]
    assert b1.edge_src.numel() == 2
    assert b1.node_y_nids is not None
    assert b1.node_y_nids.numel() == 1
    torch.testing.assert_close(b1.node_y_nids, torch.IntTensor([2]))


def test_count_node_labels_false_drop_last():
    """Test B: drop_last with count_node_labels=False."""
    dg = _make_interleaved_node_y_graph()
    # non_label_pos = [0, 1, 3, 5], batch_size=3 → 1 complete batch
    loader = DGDataLoader(
        dg, batch_size=3, count_node_labels=False, drop_last=True, on_empty=None
    )
    batches = list(loader)

    assert len(batches) == 1

    # Batch 0: slice [0, 5) → 3 non-label events (edges at pos 0,1,3) + node_y at pos 2,4
    b0 = batches[0]
    assert b0.edge_src.numel() == 3
    assert b0.node_y_nids is not None
    assert b0.node_y_nids.numel() == 2


def test_count_node_labels_false_no_node_y_falls_back_to_uniform():
    """Test C: no node_y — count_node_labels=False falls back to uniform batching."""
    edge_index = torch.IntTensor([[1, 2], [2, 3], [3, 4], [4, 5]])
    edge_time = torch.LongTensor([0, 1, 2, 3])
    data = DGData.from_raw(edge_time, edge_index)
    dg = DGraph(data)

    loader_default = DGDataLoader(dg, batch_size=2, on_empty=None)
    loader_no_count = DGDataLoader(
        dg, batch_size=2, count_node_labels=False, on_empty=None
    )

    batches_default = list(loader_default)
    batches_no_count = list(loader_no_count)

    assert len(batches_default) == len(batches_no_count)
    for b_def, b_no in zip(batches_default, batches_no_count):
        torch.testing.assert_close(b_def.edge_src, b_no.edge_src)
        torch.testing.assert_close(b_def.edge_dst, b_no.edge_dst)


def test_count_node_labels_true_default_unchanged():
    """Test D: count_node_labels=True (default) — node_y events count toward batch size."""
    dg = _make_interleaved_node_y_graph()
    # With count_node_labels=True (default) and batch_size=3:
    # total events = 6, so batches are [0,3) and [3,6)
    loader = DGDataLoader(dg, batch_size=3, on_empty=None)
    batches = list(loader)

    assert len(batches) == 2

    # Batch 0: slice [0, 3) → edges at pos 0,1 + node_y at pos 2 (only 2 edges)
    b0 = batches[0]
    assert b0.edge_src.numel() == 2
    assert b0.node_y_nids is not None
    assert b0.node_y_nids.numel() == 1

    # Batch 1: slice [3, 6) → edge at pos 3,5 + node_y at pos 4 (only 2 edges)
    b1 = batches[1]
    assert b1.edge_src.numel() == 2
    assert b1.node_y_nids is not None
    assert b1.node_y_nids.numel() == 1


def _make_leading_node_y_graph():
    """node_y at t=0 precedes every edge, like TGBSplit pulling the previous
    label timestamp to the front of the val/test splits.

    Global event sequence (sorted by time):
      pos 0: node_y (t=0)
      pos 1: edge (t=1)
      pos 2: edge (t=2)
      pos 3: edge (t=3)
      pos 4: edge (t=4)
    non_label_pos = [1, 2, 3, 4]
    """
    edge_index = torch.IntTensor([[1, 2], [2, 3], [3, 4], [4, 5]])
    edge_time = torch.LongTensor([1, 2, 3, 4])
    node_y_time = torch.LongTensor([0])
    node_y_nids = torch.IntTensor([1])
    node_y = torch.FloatTensor([[0.5]])
    data = DGData.from_raw(
        edge_time,
        edge_index,
        node_y_time=node_y_time,
        node_y_nids=node_y_nids,
        node_y=node_y,
    )
    return DGraph(data)


def test_count_node_labels_false_includes_leading_node_y():
    """Leading node_y events (before the first edge) must not be dropped."""
    dg = _make_leading_node_y_graph()
    loader = DGDataLoader(dg, batch_size=2, count_node_labels=False, on_empty=None)
    batches = list(loader)

    assert len(batches) == 2

    # Batch 0: slice [0, 3) -> node_y at pos 0 + 2 edges
    b0 = batches[0]
    assert b0.edge_src.numel() == 2
    assert b0.node_y_nids is not None
    assert b0.node_y_nids.numel() == 1
    torch.testing.assert_close(b0.node_y_nids, torch.IntTensor([1]))

    # Batch 1: slice [3, 5) -> 2 edges, no node_y
    b1 = batches[1]
    assert b1.edge_src.numel() == 2
    assert b1.node_y_nids is None or b1.node_y_nids.numel() == 0


def test_count_node_labels_false_drop_last_includes_leading_node_y():
    """Leading node_y events are kept with drop_last=True as well."""
    dg = _make_leading_node_y_graph()
    # non_label_pos = [1, 2, 3, 4], batch_size=3 -> 1 complete batch
    loader = DGDataLoader(
        dg, batch_size=3, count_node_labels=False, drop_last=True, on_empty=None
    )
    batches = list(loader)

    assert len(batches) == 1
    b0 = batches[0]
    assert b0.edge_src.numel() == 3
    assert b0.node_y_nids is not None
    assert b0.node_y_nids.numel() == 1


@pytest.mark.parametrize('drop_last', [True, False])
@pytest.mark.parametrize('unit', ['r', 's'])
def test_loader_uses_absolute_positions_in_bounded_views(drop_last, unit):
    # The event slice starts partway through timestamp 2. Both bounds matter.
    edges = torch.arange(16, dtype=torch.int32).reshape(-1, 2)
    times = torch.tensor([0, 1, 2, 2, 3, 4, 5, 6])
    dg = DGraph(DGData.from_raw(times, edges, time_delta='s'))
    view = dg.slice_time(2, 6).slice_events(3, 8)
    batches = list(
        DGDataLoader(view, batch_size=2, batch_unit=unit, drop_last=drop_last)
    )
    assert len(batches) == 2
    assert torch.cat([b.edge_src for b in batches]).tolist() == [6, 8, 10, 12]


@pytest.mark.parametrize('drop_last', [True, False])
def test_event_loader_rebases_labels_in_bounded_views(drop_last):
    # Positions [2, 6) are label, edge, label, edge. The leading label
    # belongs to the first batch, even though the first edge is at index 3.
    view = _make_interleaved_node_y_graph().slice_events(2, 6)
    batches = list(
        DGDataLoader(view, batch_size=2, count_node_labels=False, drop_last=drop_last)
    )
    assert len(batches) == 1
    assert batches[0].edge_time.tolist() == [2, 4]
    assert batches[0].node_y_nids.tolist() == [1, 2]
