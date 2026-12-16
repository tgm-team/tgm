import logging
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from tgm import TimeDeltaDG
from tgm.data import (
    DGData,
    MultiTemporalSplit,
    TemporalRatioSplit,
    TemporalSplit,
)
from tgm.exceptions import EmptyGraphError


def test_time_split_bad_args():
    with pytest.raises(ValueError):
        TemporalSplit(val_time=-1, test_time=0)
    with pytest.raises(ValueError):
        TemporalSplit(val_time=2, test_time=1)


def test_temporal_split():
    edge_time = torch.LongTensor([1, 2, 3, 4])
    edge_index = torch.IntTensor([[1, 2], [3, 4], [5, 6], [7, 8]])
    num_nodes = edge_index.max() + 1
    static_node_x = torch.rand(num_nodes, 5)

    data = DGData.from_raw(
        edge_time=edge_time,
        edge_index=edge_index,
        static_node_x=static_node_x,
    )
    split = TemporalSplit(val_time=3, test_time=4)
    train, val, test = split.apply(data)

    assert train.time_delta == TimeDeltaDG('r')
    assert val.time_delta == TimeDeltaDG('r')
    assert test.time_delta == TimeDeltaDG('r')

    assert train.time.tolist() == [1, 2]
    assert val.time.tolist() == [3]
    assert test.time.tolist() == [4]

    assert train.edge_mask.tolist() == [0, 1]
    assert val.edge_mask.tolist() == [0]
    assert test.edge_mask.tolist() == [0]

    assert train.node_x_mask is None
    assert val.node_x_mask is None
    assert test.node_x_mask is None

    assert id(train.static_node_x) == id(data.static_node_x)
    assert id(val.static_node_x) == id(data.static_node_x)
    assert id(test.static_node_x) == id(data.static_node_x)


def test_temporal_split_with_node_feats():
    edge_time = torch.LongTensor([1, 2, 3, 4])
    edge_index = torch.IntTensor([[1, 2], [3, 4], [5, 6], [7, 8]])

    node_times = torch.LongTensor([1, 2, 4])
    node_x_nids = torch.IntTensor([1, 2, 3])
    node_x = torch.rand(3, 7)
    num_nodes = edge_index.max() + 1
    static_node_x = torch.rand(num_nodes, 5)

    data = DGData.from_raw(
        edge_time=edge_time,
        edge_index=edge_index,
        static_node_x=static_node_x,
        node_x_time=node_times,
        node_x_nids=node_x_nids,
        node_x=node_x,
    )
    split = TemporalSplit(val_time=3, test_time=5)
    train, val = split.apply(data)

    assert train.time_delta == TimeDeltaDG('r')
    assert val.time_delta == TimeDeltaDG('r')

    assert train.time.tolist() == [1, 1, 2, 2]
    assert val.time.tolist() == [3, 4, 4]

    assert train.edge_mask.tolist() == [0, 2]
    assert val.edge_mask.tolist() == [0, 1]

    assert train.node_x_mask.tolist() == [1, 3]
    assert val.node_x_mask.tolist() == [2]

    assert train.node_x_nids.tolist() == [1, 2]
    assert val.node_x_nids.tolist() == [3]

    assert train.node_y_mask is None
    assert val.node_y_mask is None

    torch.testing.assert_close(train.node_x, data.node_x[:2])
    torch.testing.assert_close(val.node_x, data.node_x[2:])

    assert id(train.static_node_x) == id(data.static_node_x)
    assert id(val.static_node_x) == id(data.static_node_x)


def test_temporal_split_with_node_labels():
    edge_time = torch.LongTensor([1, 2, 3, 4])
    edge_index = torch.IntTensor([[1, 2], [3, 4], [5, 6], [7, 8]])

    node_times = torch.LongTensor([1, 2, 4])
    node_y_nids = torch.IntTensor([1, 2, 3])
    node_y = torch.rand(3, 7)
    num_nodes = edge_index.max() + 1
    static_node_x = torch.rand(num_nodes, 5)

    data = DGData.from_raw(
        edge_time=edge_time,
        edge_index=edge_index,
        static_node_x=static_node_x,
        node_y_time=node_times,
        node_y_nids=node_y_nids,
        node_y=node_y,
    )
    split = TemporalSplit(val_time=3, test_time=5)
    train, val = split.apply(data)

    assert train.time_delta == TimeDeltaDG('r')
    assert val.time_delta == TimeDeltaDG('r')

    assert train.time.tolist() == [1, 1, 2, 2]
    assert val.time.tolist() == [3, 4, 4]

    assert train.edge_mask.tolist() == [0, 2]
    assert val.edge_mask.tolist() == [0, 1]

    assert train.node_y_mask.tolist() == [1, 3]
    assert val.node_y_mask.tolist() == [2]

    assert train.node_y_nids.tolist() == [1, 2]
    assert val.node_y_nids.tolist() == [3]

    assert train.node_x_mask is None
    assert val.node_x_mask is None

    torch.testing.assert_close(train.node_y, data.node_y[:2])
    torch.testing.assert_close(val.node_y, data.node_y[2:])

    assert id(train.static_node_x) == id(data.static_node_x)
    assert id(val.static_node_x) == id(data.static_node_x)


def test_temporal_split_with_node_events_and_labels():
    edge_time = torch.LongTensor([1, 2, 3, 4])
    edge_index = torch.IntTensor([[1, 2], [3, 4], [5, 6], [7, 8]])

    node_times = torch.LongTensor([1, 2, 4])
    node_x_nids = torch.IntTensor([1, 2, 3])
    node_x = torch.rand(3, 7)
    node_y_nids = torch.IntTensor([1, 2, 3])
    node_y = torch.rand(3, 7)
    num_nodes = edge_index.max() + 1
    static_node_x = torch.rand(num_nodes, 5)

    data = DGData.from_raw(
        edge_time=edge_time,
        edge_index=edge_index,
        static_node_x=static_node_x,
        node_x_time=node_times,
        node_x_nids=node_x_nids,
        node_x=node_x,
        node_y_time=node_times,
        node_y_nids=node_y_nids,
        node_y=node_y,
    )
    split = TemporalSplit(val_time=3, test_time=5)
    train, val = split.apply(data)

    assert train.time_delta == TimeDeltaDG('r')
    assert val.time_delta == TimeDeltaDG('r')

    assert train.time.tolist() == [1, 1, 1, 2, 2, 2]
    assert val.time.tolist() == [3, 4, 4, 4]

    assert train.edge_mask.tolist() == [0, 3]
    assert val.edge_mask.tolist() == [0, 1]

    assert train.node_y_mask.tolist() == [2, 5]
    assert val.node_y_mask.tolist() == [3]

    assert train.node_y_nids.tolist() == [1, 2]
    assert val.node_y_nids.tolist() == [3]

    assert train.node_x_mask.tolist() == [1, 4]
    assert val.node_x_mask.tolist() == [2]

    assert train.node_x_nids.tolist() == [1, 2]
    assert val.node_x_nids.tolist() == [3]

    torch.testing.assert_close(train.node_y, data.node_y[:2])
    torch.testing.assert_close(val.node_y, data.node_y[2:])
    torch.testing.assert_close(train.node_x, data.node_x[:2])
    torch.testing.assert_close(val.node_x, data.node_x[2:])

    assert id(train.static_node_x) == id(data.static_node_x)
    assert id(val.static_node_x) == id(data.static_node_x)


def test_temporal_split_only_train_split():
    edge_time = torch.LongTensor([1, 2, 3, 4])
    edge_index = torch.IntTensor([[1, 2], [3, 4], [5, 6], [7, 8]])

    node_times = torch.LongTensor([0, 2, 4])
    node_x_nids = torch.IntTensor([1, 2, 3])
    node_x = torch.rand(3, 7)
    num_nodes = edge_index.max() + 1
    static_node_x = torch.rand(num_nodes, 5)

    data = DGData.from_raw(
        edge_time=edge_time,
        edge_index=edge_index,
        static_node_x=static_node_x,
        node_x_time=node_times,
        node_x_nids=node_x_nids,
        node_x=node_x,
    )
    split = TemporalSplit(val_time=5, test_time=5)
    (train,) = split.apply(data)
    assert isinstance(train, DGData)


def test_temporal_ratio_split_bad_args():
    with pytest.raises(ValueError):
        TemporalRatioSplit(train_ratio=0.1)
    with pytest.raises(ValueError):
        TemporalRatioSplit(train_ratio=-1, val_ratio=0, test_ratio=1)
    with pytest.raises(ValueError):
        TemporalRatioSplit(train_ratio=0.1, val_ratio=0.1, test_ratio=0.1)
    with pytest.raises(ValueError):
        TemporalRatioSplit(train_ratio=0.4, val_ratio=0.4, test_ratio=0.4)


def test_temporal_ratio_split():
    edge_time = torch.LongTensor([1, 2, 3, 4])
    edge_index = torch.IntTensor([[1, 2], [3, 4], [5, 6], [7, 8]])
    num_nodes = edge_index.max() + 1
    static_node_x = torch.rand(num_nodes, 5)

    data = DGData.from_raw(
        edge_time=edge_time,
        edge_index=edge_index,
        static_node_x=static_node_x,
    )
    split = TemporalRatioSplit(train_ratio=0.5, val_ratio=0.25, test_ratio=0.25)
    train, val, test = split.apply(data)

    assert train.time_delta == TimeDeltaDG('r')
    assert val.time_delta == TimeDeltaDG('r')
    assert test.time_delta == TimeDeltaDG('r')

    assert train.time.tolist() == [1, 2]
    assert val.time.tolist() == [3]
    assert test.time.tolist() == [4]

    assert train.edge_mask.tolist() == [0, 1]
    assert val.edge_mask.tolist() == [0]
    assert test.edge_mask.tolist() == [0]

    assert train.node_x_mask is None
    assert val.node_x_mask is None
    assert test.node_x_mask is None

    assert id(train.static_node_x) == id(data.static_node_x)
    assert id(val.static_node_x) == id(data.static_node_x)
    assert id(test.static_node_x) == id(data.static_node_x)


def test_temporal_ratio_split_with_node_type():
    edge_time = torch.LongTensor([1, 2, 3, 4])
    edge_index = torch.IntTensor([[1, 2], [3, 4], [5, 6], [7, 8]])
    num_nodes = edge_index.max() + 1
    node_type = torch.arange(num_nodes, dtype=torch.int32)

    data = DGData.from_raw(
        edge_time=edge_time,
        edge_index=edge_index,
        node_type=node_type,
    )
    split = TemporalRatioSplit(train_ratio=0.5, val_ratio=0.25, test_ratio=0.25)
    train, val, test = split.apply(data)

    assert train.time_delta == TimeDeltaDG('r')
    assert val.time_delta == TimeDeltaDG('r')
    assert test.time_delta == TimeDeltaDG('r')

    assert train.time.tolist() == [1, 2]
    assert val.time.tolist() == [3]
    assert test.time.tolist() == [4]

    assert train.edge_mask.tolist() == [0, 1]
    assert val.edge_mask.tolist() == [0]
    assert test.edge_mask.tolist() == [0]

    assert train.node_x_mask is None
    assert val.node_x_mask is None
    assert test.node_x_mask is None

    assert train.node_y_mask is None
    assert val.node_y_mask is None
    assert test.node_y_mask is None

    assert id(train.node_type) == id(data.node_type)
    assert id(val.node_type) == id(data.node_type)
    assert id(test.node_type) == id(data.node_type)


def test_temporal_ratio_split_with_node_feats():
    edge_time = torch.LongTensor([1, 2, 3, 4])
    edge_index = torch.IntTensor([[1, 2], [3, 4], [5, 6], [7, 8]])

    node_times = torch.LongTensor([1, 2, 4])
    node_x_nids = torch.IntTensor([1, 2, 3])
    node_x = torch.rand(3, 7)
    num_nodes = edge_index.max() + 1
    static_node_x = torch.rand(num_nodes, 5)

    data = DGData.from_raw(
        edge_time=edge_time,
        edge_index=edge_index,
        static_node_x=static_node_x,
        node_x_time=node_times,
        node_x_nids=node_x_nids,
        node_x=node_x,
    )
    split = TemporalRatioSplit(train_ratio=0.5, val_ratio=0.5, test_ratio=0)
    train, val = split.apply(data)

    assert isinstance(train, DGData)
    assert isinstance(val, DGData)

    assert train.time_delta == TimeDeltaDG('r')
    assert val.time_delta == TimeDeltaDG('r')

    assert train.time.tolist() == [1, 1, 2, 2]
    assert val.time.tolist() == [3, 4, 4]

    assert train.edge_mask.tolist() == [0, 2]
    assert val.edge_mask.tolist() == [0, 1]

    assert train.node_x_mask.tolist() == [1, 3]
    assert val.node_x_mask.tolist() == [2]

    assert train.node_x_nids.tolist() == [1, 2]
    assert val.node_x_nids.tolist() == [3]

    torch.testing.assert_close(train.node_x, data.node_x[:2])
    torch.testing.assert_close(val.node_x, data.node_x[2:])

    assert id(train.static_node_x) == id(data.static_node_x)
    assert id(val.static_node_x) == id(data.static_node_x)


def test_temporal_ratio_split_only_train_split():
    edge_time = torch.LongTensor([1, 2, 3, 4])
    edge_index = torch.IntTensor([[1, 2], [3, 4], [5, 6], [7, 8]])
    edge_type = torch.IntTensor([0, 1, 2, 3])

    node_times = torch.LongTensor([0, 2, 4])
    node_x_nids = torch.IntTensor([1, 2, 3])
    node_x = torch.rand(3, 7)
    num_nodes = edge_index.max() + 1
    static_node_x = torch.rand(num_nodes, 5)
    node_type = torch.arange(9, dtype=torch.int32)

    data = DGData.from_raw(
        edge_time=edge_time,
        edge_index=edge_index,
        static_node_x=static_node_x,
        node_x_time=node_times,
        node_x_nids=node_x_nids,
        node_x=node_x,
        edge_type=edge_type,
        node_type=node_type,
    )
    split = TemporalRatioSplit(train_ratio=1, val_ratio=0, test_ratio=0)
    (train,) = split.apply(data)
    assert isinstance(train, DGData)


@pytest.fixture
def tgb_dataset_factory():
    def _make_dataset(split: str = 'all', with_node_feats: bool = False, thgl=False):
        splits = {'train': 7, 'val': 2, 'test': 1, 'all': 10}
        num_events = splits['all']

        sources = np.random.randint(0, 1000, size=num_events)
        destinations = np.random.randint(0, 1000, size=num_events)
        edge_type = np.arange(num_events) if thgl else None
        timestamps = np.arange(num_events)

        train_indices = np.arange(0, splits['train'])
        val_indices = np.arange(splits['train'], splits['train'] + splits['val'])
        test_indices = np.arange(splits['train'] + splits['val'], num_events)

        train_mask = np.zeros(num_events, dtype=bool)
        val_mask = np.zeros(num_events, dtype=bool)
        test_mask = np.zeros(num_events, dtype=bool)
        train_mask[train_indices] = True
        val_mask[val_indices] = True
        test_mask[test_indices] = True

        mock_dataset = MagicMock()
        mock_dataset.num_edges = num_events

        data = {
            'sources': sources,
            'destinations': destinations,
            'timestamps': timestamps,
            'edge_feat': None,
            'edge_type': edge_type,
        }
        mock_dataset.train_mask = train_mask
        mock_dataset.val_mask = val_mask
        mock_dataset.test_mask = test_mask

        if split != 'all':
            mask = {'train': train_mask, 'val': val_mask, 'test': test_mask}[split]
            data['sources'] = data['sources'][mask]
            data['destinations'] = data['destinations'][mask]
            data['timestamps'] = data['timestamps'][mask]
            if thgl:
                data['edge_type'] = data['edge_type'][mask]

            # fabricate dummy masks that match this sliced view
            n = len(data['timestamps'])
            mock_dataset.train_mask = np.ones(n, dtype=bool)
            mock_dataset.val_mask = np.ones(n, dtype=bool)
            mock_dataset.test_mask = np.ones(n, dtype=bool)

        num_nodes = 1 + max(np.max(data['sources']), np.max(data['destinations']))

        mock_dataset.full_data = data
        mock_dataset.node_feat = (
            np.random.rand(num_nodes, 10) if with_node_feats else None
        )

        if thgl:
            mock_dataset.node_type = np.arange(num_nodes) if thgl else None

        mock_dataset.full_data['node_label_dict'] = {}
        for i in range(5):
            mock_dataset.full_data['node_label_dict'][i] = {i: np.zeros(10)}

        return mock_dataset

    return _make_dataset


def test_tgbl_split_matches(tgb_dataset_factory):
    name = 'tgbl-wiki'
    loader_path = 'tgb.linkproppred.dataset.LinkPropPredDataset'

    dataset = tgb_dataset_factory(split='all', with_node_feats=True)
    with patch(loader_path, return_value=dataset):
        data = DGData.from_tgb(name)
        train, val, test = data.split()

    split_map = {'train': train, 'val': val, 'test': test}
    for split in ['train', 'val', 'test']:
        dataset_split = tgb_dataset_factory(split=split, with_node_feats=True)
        with patch(loader_path, return_value=dataset_split):
            expected = DGData.from_tgb(name)
            actual = split_map[split]

            torch.testing.assert_close(expected.time, actual.time)
            torch.testing.assert_close(expected.edge_mask, actual.edge_mask)
            torch.testing.assert_close(data.node_x, actual.node_x)
            torch.testing.assert_close(data.static_node_x, actual.static_node_x)


def test_tgbn_split_matches(tgb_dataset_factory):
    name = 'tgbn-trade'
    loader_path = 'tgb.nodeproppred.dataset.NodePropPredDataset'

    dataset = tgb_dataset_factory(split='all', with_node_feats=True)
    with patch(loader_path, return_value=dataset):
        data = DGData.from_tgb(name)
        train, val, test = data.split()

    split_map = {'train': train, 'val': val, 'test': test}
    for split in ['train', 'val', 'test']:
        dataset_split = tgb_dataset_factory(split=split, with_node_feats=True)
        with patch(loader_path, return_value=dataset_split):
            expected = DGData.from_tgb(name)
            actual = split_map[split]

            assert expected.time_delta == actual.time_delta
            torch.testing.assert_close(expected.time, actual.time)
            torch.testing.assert_close(expected.edge_mask, actual.edge_mask)
            torch.testing.assert_close(data.static_node_x, actual.static_node_x)

            if split == 'train':
                torch.testing.assert_close(expected.node_x_mask, actual.node_x_mask)
                torch.testing.assert_close(expected.node_x_nids, actual.node_x_nids)
                torch.testing.assert_close(data.node_x, actual.node_x)
            else:
                assert actual.node_x_mask is None
                assert actual.node_x_nids is None
                assert actual.node_x is None


def test_thgl_split_matches(tgb_dataset_factory):
    name = 'thgl-software'
    loader_path = 'tgb.linkproppred.dataset.LinkPropPredDataset'

    dataset = tgb_dataset_factory(split='all', with_node_feats=False, thgl=True)
    with patch(loader_path, return_value=dataset):
        data = DGData.from_tgb(name)
        train, val, test = data.split()

    split_map = {'train': train, 'val': val, 'test': test}
    for split in ['train', 'val', 'test']:
        dataset_split = tgb_dataset_factory(
            split=split, with_node_feats=False, thgl=True
        )
        with patch(loader_path, return_value=dataset_split):
            expected = DGData.from_tgb(name)
            actual = split_map[split]

            torch.testing.assert_close(expected.time, actual.time)
            torch.testing.assert_close(expected.edge_mask, actual.edge_mask)
            torch.testing.assert_close(expected.edge_type, actual.edge_type)
            torch.testing.assert_close(data.static_node_x, actual.static_node_x)
            torch.testing.assert_close(data.node_type, actual.node_type)


def test_multi_temporal_split_bad_args():
    with pytest.raises(ValueError):
        MultiTemporalSplit(())
    with pytest.raises(ValueError):
        MultiTemporalSplit([])
    with pytest.raises(ValueError):
        MultiTemporalSplit((-1, 2))
    with pytest.raises(ValueError):
        MultiTemporalSplit((2, 2))
    with pytest.raises(ValueError):
        MultiTemporalSplit((3, 1))
    with pytest.raises(ValueError):
        MultiTemporalSplit((1, 4, 4, 7))
    with pytest.raises(TypeError):
        MultiTemporalSplit((True,))
    with pytest.raises(TypeError):
        MultiTemporalSplit((False, 2))
    with pytest.raises(TypeError):
        MultiTemporalSplit((0, True))
    with pytest.raises(TypeError):
        MultiTemporalSplit((1.5, 3))  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        MultiTemporalSplit(('2', 4))  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        MultiTemporalSplit((1, 2), drop_empty=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        MultiTemporalSplit((1, 2), drop_empty='yes')  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        MultiTemporalSplit((1, 2), split_names='abc')
    with pytest.raises(TypeError):
        MultiTemporalSplit((1, 2), split_names=b'abc')  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        MultiTemporalSplit((1, 2), split_names=('train', 'val'))
    with pytest.raises(ValueError):
        MultiTemporalSplit((1, 2), split_names=('train', 'val', 'test', 'extra'))
    with pytest.raises(TypeError):
        MultiTemporalSplit((1, 2), split_names=('train', 1, 'test'))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        MultiTemporalSplit((1, 2), split_names=('train', '', 'test'))

    named = MultiTemporalSplit((1, 2), split_names=['train', 'val', 'test'])
    assert named.split_names == ('train', 'val', 'test')
    assert named.drop_empty is False


def test_multi_temporal_split_three_way_and_boundary_exclusivity():
    edge_time = torch.LongTensor([0, 2, 3, 4, 5, 6])
    edge_index = torch.IntTensor([[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 6]])
    static_node_x = torch.rand(7, 4)
    data = DGData.from_raw(
        edge_time=edge_time,
        edge_index=edge_index,
        static_node_x=static_node_x,
    )

    multi_split = MultiTemporalSplit([np.int64(3), 5])
    assert multi_split.split_times == (3, 5)
    assert all(type(t) is int for t in multi_split.split_times)
    train, val, test = multi_split.apply(data)

    # Half-open intervals: (-inf, 3), [3, 5), [5, inf)
    assert train.time.tolist() == [0, 2]
    assert val.time.tolist() == [3, 4]
    assert test.time.tolist() == [5, 6]

    assert train.edge_mask.tolist() == [0, 1]
    assert val.edge_mask.tolist() == [0, 1]
    assert test.edge_mask.tolist() == [0, 1]

    assert id(train.static_node_x) == id(data.static_node_x)
    assert id(val.static_node_x) == id(data.static_node_x)
    assert id(test.static_node_x) == id(data.static_node_x)

    # Matches TemporalSplit(3, 5) identically
    ref_train, ref_val, ref_test = TemporalSplit(val_time=3, test_time=5).apply(data)
    for actual, expected in (
        (train, ref_train),
        (val, ref_val),
        (test, ref_test),
    ):
        torch.testing.assert_close(actual.time, expected.time)
        torch.testing.assert_close(actual.edge_index, expected.edge_index)


def test_multi_temporal_split_four_way_with_node_events_and_labels():
    edge_time = torch.LongTensor([0, 1, 2, 3, 4, 5, 6, 7])
    edge_index = torch.IntTensor(
        [[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 6], [6, 7], [7, 8]]
    )
    edge_x = torch.arange(8, dtype=torch.float32).unsqueeze(1)
    edge_type = torch.arange(8, dtype=torch.int32)
    node_x_time = torch.LongTensor([0, 2, 4, 6])
    node_x_nids = torch.IntTensor([1, 2, 3, 4])
    node_x = torch.rand(4, 3)
    node_y_time = torch.LongTensor([1, 5])
    node_y_nids = torch.IntTensor([2, 6])
    node_y = torch.rand(2, 2)
    static_node_x = torch.rand(9, 5)
    node_type = torch.arange(9, dtype=torch.int32)

    data = DGData.from_raw(
        edge_time=edge_time,
        edge_index=edge_index,
        edge_x=edge_x,
        node_x_time=node_x_time,
        node_x_nids=node_x_nids,
        node_x=node_x,
        node_y_time=node_y_time,
        node_y_nids=node_y_nids,
        node_y=node_y,
        static_node_x=static_node_x,
        edge_type=edge_type,
        node_type=node_type,
    )

    s0, s1, s2, s3 = data.split(MultiTemporalSplit((2, 4, 6)))

    assert s0.time[s0.edge_mask].tolist() == [0, 1]
    assert s1.time[s1.edge_mask].tolist() == [2, 3]
    assert s2.time[s2.edge_mask].tolist() == [4, 5]
    assert s3.time[s3.edge_mask].tolist() == [6, 7]

    assert s0.node_x_nids.tolist() == [1]
    assert s1.node_x_nids.tolist() == [2]
    assert s2.node_x_nids.tolist() == [3]
    assert s3.node_x_nids.tolist() == [4]

    assert s0.node_y_nids.tolist() == [2]
    assert s1.node_y_nids is None
    assert s2.node_y_nids.tolist() == [6]
    assert s3.node_y_nids is None

    for split_idx, split_part in enumerate((s0, s1, s2, s3)):
        assert split_part.time_delta == TimeDeltaDG('r')
        assert id(split_part.static_node_x) == id(data.static_node_x)
        assert id(split_part.node_type) == id(data.node_type)
        torch.testing.assert_close(
            split_part.edge_x, edge_x[2 * split_idx : 2 * (split_idx + 1)]
        )
        torch.testing.assert_close(
            split_part.edge_type, edge_type[2 * split_idx : 2 * (split_idx + 1)]
        )


def test_multi_temporal_split_empty_intervals_raise_by_default_and_drop_when_enabled(
    caplog,
):
    edge_time = torch.LongTensor([1, 2, 10, 11])
    edge_index = torch.IntTensor([[0, 1], [1, 2], [2, 3], [3, 4]])
    data = DGData.from_raw(edge_time=edge_time, edge_index=edge_index)

    # Leading empty interval: (-inf, 0) has 0 edges (unnamed)
    with pytest.raises(EmptyGraphError) as exc_lead:
        MultiTemporalSplit((0, 3, 10)).apply(data)
    lead_msg = str(exc_lead.value)
    assert 'split 0' in lead_msg
    assert '[-inf, 0)' in lead_msg
    assert 'drop_empty=True' in lead_msg
    assert 'slice_time' in lead_msg

    # Leading empty interval with custom split_names
    with pytest.raises(EmptyGraphError) as exc_lead_named:
        MultiTemporalSplit(
            (0, 3, 10), split_names=('warmup', 'train', 'val', 'test')
        ).apply(data)
    assert "split 0 ('warmup')" in str(exc_lead_named.value)
    assert '[-inf, 0)' in str(exc_lead_named.value)

    # Middle empty interval: [3, 10) has 0 edges
    with pytest.raises(EmptyGraphError) as exc_mid:
        MultiTemporalSplit((3, 10), split_names=('train', 'gap', 'test')).apply(data)
    assert "split 1 ('gap')" in str(exc_mid.value)
    assert '[3, 10)' in str(exc_mid.value)

    # Trailing empty interval: [20, inf) has 0 edges
    with pytest.raises(EmptyGraphError) as exc_tail:
        MultiTemporalSplit((5, 20), split_names=('train', 'val', 'tail')).apply(data)
    assert "split 2 ('tail')" in str(exc_tail.value)
    assert '[20, inf)' in str(exc_tail.value)

    # Explicit drop_empty=True logs warning and skips empty intervals
    with caplog.at_level(logging.WARNING, logger='tgm.data.split'):
        splits = MultiTemporalSplit(
            (0, 3, 10),
            drop_empty=True,
            split_names=('lead', 'first', 'gap', 'last'),
        ).apply(data)
    assert len(splits) == 2
    assert splits[0].time.tolist() == [1, 2]
    assert splits[1].time.tolist() == [10, 11]
    warnings_text = '\n'.join(
        r.getMessage() for r in caplog.records if r.levelno == logging.WARNING
    )
    assert "0 ('lead')" in warnings_text
    assert "2 ('gap')" in warnings_text
