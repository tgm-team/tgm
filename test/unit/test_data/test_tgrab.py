import random
import warnings
from collections import defaultdict, deque
from dataclasses import FrozenInstanceError, replace

import numpy as np
import pytest
import torch

from tgm import DGraph, TimeDeltaDG
from tgm.data import (
    DGData,
    DGDataLoader,
    MultiTemporalSplit,
    TemporalSplit,
    TGRABSplit,
)
from tgm.data.tgrab import (
    TGRABEvaluator,
    TGRABMetadata,
    build_tgrab_targets,
    compute_tgrab_snapshot_metrics,
    generate_cause_effect,
    generate_long_range,
    generate_periodicity_det,
    generate_periodicity_sto,
    get_tgrab_eval_pairs,
    get_tgrab_metadata,
    load_tgrab,
    slice_tgrab_splits,
)
from tgm.exceptions import EmptyGraphError


def _edges_by_timestamp(data: DGData) -> dict[int, set[tuple[int, int]]]:
    by_t: dict[int, set[tuple[int, int]]] = defaultdict(set)
    times = data.time[data.edge_mask].tolist()
    edges = data.edge_index.tolist()
    for t, (u, v) in zip(times, edges):
        by_t[t].add((u, v))
    return by_t


def _assert_dg_data_equal(a: DGData, b: DGData) -> None:
    torch.testing.assert_close(a.edge_index, b.edge_index)
    torch.testing.assert_close(a.time, b.time)
    torch.testing.assert_close(a.edge_mask, b.edge_mask)
    if a.edge_x is None:
        assert b.edge_x is None
    else:
        assert b.edge_x is not None
        torch.testing.assert_close(a.edge_x, b.edge_x)
    if a.static_node_x is None:
        assert b.static_node_x is None
    else:
        assert b.static_node_x is not None
        torch.testing.assert_close(a.static_node_x, b.static_node_x)
    assert a.time_delta == b.time_delta


# ---------------------------------------------------------------------------
# 1. Name parsing, kwargs overrides, and validation
# ---------------------------------------------------------------------------


def test_load_tgrab_name_parsing_and_overrides():
    # Periodicity deterministic: bare and parameterized + kwargs override
    det_bare = load_tgrab(
        'tgrab-periodicity-det',
        num_nodes=12,
        p=0.3,
        num_train_periods=2,
        num_val_periods=1,
        num_test_periods=1,
        seed=7,
    )
    det_ref = generate_periodicity_det(
        k=2,
        n=1,
        num_nodes=12,
        p=0.3,
        num_train_periods=2,
        num_val_periods=1,
        num_test_periods=1,
        seed=7,
    )
    _assert_dg_data_equal(det_bare, det_ref)

    det_named = load_tgrab(
        'tgrab-periodicity-det-k3-n2',
        num_nodes=12,
        p=0.3,
        num_train_periods=1,
        num_val_periods=1,
        num_test_periods=1,
        seed=3,
    )
    det_named_ref = generate_periodicity_det(
        k=3,
        n=2,
        num_nodes=12,
        p=0.3,
        num_train_periods=1,
        num_val_periods=1,
        num_test_periods=1,
        seed=3,
    )
    _assert_dg_data_equal(det_named, det_named_ref)

    det_override = load_tgrab(
        'tgrab-periodicity-det-k3-n2',
        k=2,
        n=1,
        num_nodes=12,
        p=0.3,
        num_train_periods=2,
        num_val_periods=1,
        num_test_periods=1,
        seed=7,
    )
    _assert_dg_data_equal(det_override, det_ref)

    # Periodicity stochastic: bare, -k-n, -p, and combined
    sto_named = load_tgrab(
        'tgrab-periodicity-sto-k3-n2-p0.5',
        num_nodes=15,
        num_train_periods=1,
        num_val_periods=1,
        num_test_periods=1,
        seed=5,
    )
    sto_ref = generate_periodicity_sto(
        k=3,
        n=2,
        p_in=0.5,
        num_nodes=15,
        num_train_periods=1,
        num_val_periods=1,
        num_test_periods=1,
        seed=5,
    )
    _assert_dg_data_equal(sto_named, sto_ref)

    sto_p_only = load_tgrab(
        'tgrab-periodicity-sto-p0.6',
        num_nodes=15,
        num_train_periods=1,
        num_val_periods=1,
        num_test_periods=1,
        seed=5,
    )
    sto_p_only_ref = generate_periodicity_sto(
        k=2,
        n=1,
        p_in=0.6,
        num_nodes=15,
        num_train_periods=1,
        num_val_periods=1,
        num_test_periods=1,
        seed=5,
    )
    _assert_dg_data_equal(sto_p_only, sto_p_only_ref)

    # Cause-and-Effect: bare, -l, and override
    ce_named = load_tgrab(
        'tgrab-cause-effect-l4', num_nodes=15, p=0.2, num_effect_steps=20, seed=11
    )
    ce_ref = generate_cause_effect(
        lag=4, num_nodes=15, p=0.2, num_effect_steps=20, seed=11
    )
    _assert_dg_data_equal(ce_named, ce_ref)

    ce_override = load_tgrab(
        'tgrab-cause-effect-l99',
        lag=4,
        num_nodes=15,
        p=0.2,
        num_effect_steps=20,
        seed=11,
    )
    _assert_dg_data_equal(ce_override, ce_ref)

    # Long-Range: bare, -l-d, -l-d-p, -p, and override
    lr_named = load_tgrab(
        'tgrab-long-range-l2-d3-p2', num_nodes=16, num_effect_steps=20, seed=13
    )
    lr_ref = generate_long_range(
        lag=2, distance=3, num_paths=2, num_nodes=16, num_effect_steps=20, seed=13
    )
    _assert_dg_data_equal(lr_named, lr_ref)

    lr_p_only = load_tgrab(
        'tgrab-long-range-p2', num_nodes=16, num_effect_steps=20, seed=13
    )
    lr_p_only_ref = generate_long_range(
        lag=1, distance=1, num_paths=2, num_nodes=16, num_effect_steps=20, seed=13
    )
    _assert_dg_data_equal(lr_p_only, lr_p_only_ref)

    lr_override = load_tgrab(
        'tgrab-long-range-l5-d4-p4',
        lag=2,
        distance=3,
        num_paths=2,
        num_nodes=16,
        num_effect_steps=20,
        seed=13,
    )
    _assert_dg_data_equal(lr_override, lr_ref)


@pytest.mark.parametrize(
    'bad_name',
    [
        '',
        'tgrab-unknown',
        'periodicity-det',
        'tgrab-periodicity-det-k2',
        'tgrab-periodicity-det-n2',
        'tgrab-cause-effect-l',
        'tgrab-long-range-l2',
        'tgrab-long-range-d2',
        'tgrab-cause-effect-l1\n',
        123,
    ],
)
def test_load_tgrab_invalid_names(bad_name):
    with pytest.raises(ValueError):
        load_tgrab(bad_name)


def test_generator_parameter_validation():
    # Periodicity det
    with pytest.raises(ValueError):
        generate_periodicity_det(k=0)
    with pytest.raises(ValueError):
        generate_periodicity_det(n=0)
    with pytest.raises(ValueError):
        generate_periodicity_det(num_nodes=1)
    with pytest.raises(ValueError):
        generate_periodicity_det(p=-0.1)
    with pytest.raises(ValueError):
        generate_periodicity_det(p=1.1)
    with pytest.raises(ValueError):
        generate_periodicity_det(p=float('nan'))
    with pytest.raises(TypeError):
        generate_periodicity_det(k=True)
    with pytest.raises(TypeError):
        generate_periodicity_det(p=True)
    with pytest.raises(EmptyGraphError):
        generate_periodicity_det(
            k=2,
            n=1,
            num_nodes=10,
            p=0.0,
            num_train_periods=1,
            num_val_periods=1,
            num_test_periods=1,
        )

    # Periodicity sto
    with pytest.raises(ValueError):
        generate_periodicity_sto(num_communities=0)
    with pytest.raises(ValueError):
        generate_periodicity_sto(num_nodes=5, num_communities=6)
    with pytest.raises(ValueError):
        generate_periodicity_sto(p_in=1.5)
    with pytest.raises(ValueError):
        generate_periodicity_sto(p_out=-0.01)
    with pytest.raises(EmptyGraphError):
        generate_periodicity_sto(
            num_nodes=10,
            p_in=0.0,
            p_out=0.0,
            num_train_periods=1,
            num_val_periods=1,
            num_test_periods=1,
        )

    # Cause-and-Effect
    with pytest.raises(ValueError):
        generate_cause_effect(lag=0)
    with pytest.raises(ValueError):
        generate_cause_effect(num_nodes=2)
    with pytest.raises(ValueError):
        generate_cause_effect(num_effect_steps=0)
    with pytest.raises(ValueError):
        generate_cause_effect(val_ratio=0.0)
    with pytest.raises(ValueError):
        generate_cause_effect(val_ratio=0.5, test_ratio=0.5)
    with pytest.raises(ValueError):
        generate_cause_effect(num_effect_steps=2, val_ratio=0.1, test_ratio=0.1)
    with pytest.raises(ValueError):
        generate_cause_effect(
            lag=20, num_effect_steps=20, val_ratio=0.4, test_ratio=0.4
        )
    with pytest.raises(ValueError):
        generate_cause_effect(
            num_effect_steps=30, test_inductive_ratio=0.2, test_inductive_node_ratio=0.0
        )
    with pytest.raises(ValueError):
        generate_cause_effect(
            lag=10,
            num_effect_steps=30,
            test_inductive_ratio=0.1,
            test_inductive_node_ratio=0.2,
        )
    with pytest.raises(ValueError):
        generate_cause_effect(
            lag=1,
            num_nodes=5,
            num_effect_steps=30,
            test_inductive_ratio=0.2,
            test_inductive_node_ratio=0.2,
        )
    with pytest.raises(EmptyGraphError):
        generate_cause_effect(num_nodes=10, p=0.0, num_effect_steps=20)

    # Long-Range
    with pytest.raises(ValueError):
        generate_long_range(lag=0)
    with pytest.raises(ValueError):
        generate_long_range(distance=0)
    with pytest.raises(ValueError):
        generate_long_range(num_paths=0)
    with pytest.raises(ValueError):
        generate_long_range(distance=3, num_paths=2, num_nodes=7)  # needs >= 2 + 6 = 8
    with pytest.raises(ValueError):
        generate_long_range(val_ratio=0.0)
    with pytest.raises(ValueError):
        generate_long_range(val_ratio=0.6, test_ratio=0.4)
    with pytest.raises(ValueError):
        generate_long_range(num_effect_steps=2, val_ratio=0.1, test_ratio=0.1)
    with pytest.raises(ValueError):
        generate_long_range(lag=20, num_effect_steps=20, val_ratio=0.4, test_ratio=0.4)


# ---------------------------------------------------------------------------
# 2. Zero UserWarnings, exact dtypes, node features, undirected toggle
# ---------------------------------------------------------------------------


def test_zero_user_warnings_and_exact_dtypes():
    factories = [
        lambda: generate_periodicity_det(
            k=2,
            n=2,
            num_nodes=15,
            p=0.3,
            num_train_periods=2,
            num_val_periods=1,
            num_test_periods=1,
            seed=0,
        ),
        lambda: generate_periodicity_sto(
            k=2,
            n=1,
            num_nodes=15,
            p_in=0.8,
            p_out=0.05,
            num_train_periods=2,
            num_val_periods=1,
            num_test_periods=1,
            seed=0,
        ),
        lambda: generate_cause_effect(lag=2, num_nodes=15, p=0.2, num_effect_steps=20),
        lambda: generate_long_range(
            lag=2, distance=2, num_paths=2, num_nodes=15, num_effect_steps=20
        ),
    ]
    for factory in factories:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            data = factory()
        user_warnings = [w for w in caught if issubclass(w.category, UserWarning)]
        assert user_warnings == []

        assert data.edge_index.dtype == torch.int32
        assert data.time.dtype == torch.int64
        assert data.edge_x is not None
        assert data.edge_x.dtype == torch.float32
        assert data.edge_x.shape == (data.edge_index.shape[0], 1)
        torch.testing.assert_close(
            data.edge_x, torch.ones((data.edge_index.shape[0], 1), dtype=torch.float32)
        )
        assert data.static_node_x is not None
        assert data.static_node_x.dtype == torch.float32
        torch.testing.assert_close(
            data.static_node_x, torch.eye(15, dtype=torch.float32)
        )
        assert data.time_delta == TimeDeltaDG('s')


def test_include_node_features_false_and_undirected_toggle():
    for fn, kwargs in [
        (
            generate_periodicity_det,
            dict(
                k=2,
                n=2,
                num_nodes=14,
                p=0.3,
                num_train_periods=2,
                num_val_periods=1,
                num_test_periods=1,
                seed=4,
            ),
        ),
        (
            generate_periodicity_sto,
            dict(
                k=2,
                n=1,
                num_nodes=14,
                p_in=0.8,
                p_out=0.05,
                num_train_periods=2,
                num_val_periods=1,
                num_test_periods=1,
                seed=4,
            ),
        ),
        (
            generate_cause_effect,
            dict(lag=2, num_nodes=14, p=0.2, num_effect_steps=20, seed=4),
        ),
        (
            generate_long_range,
            dict(
                lag=2,
                distance=2,
                num_paths=2,
                num_nodes=14,
                num_effect_steps=20,
                seed=4,
            ),
        ),
    ]:
        no_feat = fn(**kwargs, include_node_features=False)
        assert no_feat.static_node_x is None

        undir = fn(**kwargs, undirected=True)
        directed = fn(**kwargs, undirected=False)
        assert undir.edge_index.shape[0] == 2 * directed.edge_index.shape[0]
        # Canonical undirected=False emits strictly u < v
        assert (directed.edge_index[:, 0] < directed.edge_index[:, 1]).all()

        undir_by_t = _edges_by_timestamp(undir)
        dir_by_t = _edges_by_timestamp(directed)
        assert set(undir_by_t.keys()) == set(dir_by_t.keys())
        for t, edges_dir in dir_by_t.items():
            expected_undir = edges_dir | {(v, u) for u, v in edges_dir}
            assert undir_by_t[t] == expected_undir


# ---------------------------------------------------------------------------
# 3. Determinism & isolated RNG (including BUG-8.1 SBM seed regression)
# ---------------------------------------------------------------------------


def test_determinism_and_isolated_rng_state():
    random.seed(12345)
    np.random.seed(67890)
    py_state_before = random.getstate()
    np_state_before = np.random.get_state()

    generators = [
        lambda s: generate_periodicity_det(
            k=2,
            n=2,
            num_nodes=18,
            p=0.25,
            num_train_periods=2,
            num_val_periods=1,
            num_test_periods=1,
            seed=s,
        ),
        lambda s: generate_periodicity_sto(
            k=2,
            n=1,
            num_nodes=18,
            p_in=0.8,
            p_out=0.05,
            num_train_periods=2,
            num_val_periods=1,
            num_test_periods=1,
            seed=s,
        ),
        lambda s: generate_cause_effect(
            lag=2, num_nodes=18, p=0.2, num_effect_steps=20, seed=s
        ),
        lambda s: generate_long_range(
            lag=2, distance=2, num_paths=2, num_nodes=18, num_effect_steps=20, seed=s
        ),
    ]

    for gen in generators:
        a = gen(42)
        b = gen(42)
        c = gen(43)
        _assert_dg_data_equal(a, b)
        assert not torch.equal(a.edge_index, c.edge_index)

    # Regression for BUG-8.1: SBM community assignments must vary across seeds
    # even when intra/inter probabilities are deterministic (p_in=1.0, p_out=0.0).
    sbm_0 = generate_periodicity_sto(
        k=2,
        n=1,
        num_nodes=24,
        num_communities=3,
        p_in=1.0,
        p_out=0.0,
        num_train_periods=1,
        num_val_periods=1,
        num_test_periods=1,
        seed=0,
    )
    sbm_1 = generate_periodicity_sto(
        k=2,
        n=1,
        num_nodes=24,
        num_communities=3,
        p_in=1.0,
        p_out=0.0,
        num_train_periods=1,
        num_val_periods=1,
        num_test_periods=1,
        seed=1,
    )
    assert _edges_by_timestamp(sbm_0)[0] != _edges_by_timestamp(sbm_1)[0]

    # Global Python and NumPy RNG states must be completely untouched
    assert random.getstate() == py_state_before
    np_state_after = np.random.get_state()
    assert np_state_after[0] == np_state_before[0]
    assert np.array_equal(np_state_after[1], np_state_before[1])
    assert np_state_after[2:] == np_state_before[2:]


# ---------------------------------------------------------------------------
# 4. Periodicity Deterministic
# ---------------------------------------------------------------------------


def test_periodicity_det_structure_splits_and_er_density():
    k, n = 3, 4
    n_tr, n_val, n_test = 5, 2, 2
    num_nodes, p = 30, 0.2
    period_len = k * n
    expected_T = (n_tr + n_val + n_test) * period_len

    data = generate_periodicity_det(
        k=k,
        n=n,
        num_nodes=num_nodes,
        p=p,
        num_train_periods=n_tr,
        num_val_periods=n_val,
        num_test_periods=n_test,
        seed=0,
    )

    # No self-loops
    assert (data.edge_index[:, 0] != data.edge_index[:, 1]).all()

    by_t = _edges_by_timestamp(data)
    assert len(by_t) == expected_T
    assert min(by_t.keys()) == 0
    assert max(by_t.keys()) == expected_T - 1

    # Exact periodicity E_t == E_{t mod (kn)} and constant across n-step blocks
    for t in range(expected_T):
        assert by_t[t] == by_t[t % period_len]
        block_start = (t // n) * n
        assert by_t[t] == by_t[block_start]

    # Exact split boundaries & TGRABSplit metadata
    val_time = n_tr * period_len
    test_time = (n_tr + n_val) * period_len
    expected_meta = TGRABMetadata(
        task='periodicity',
        num_nodes=num_nodes,
        num_snapshots=expected_T,
        split_names=('train', 'val', 'test'),
        split_bounds=((0, val_time), (val_time, test_time), (test_time, expected_T)),
        eval_start_times=(0, val_time, test_time),
        undirected=True,
        lag=None,
        period_repeat=n,
        num_patterns=k,
    )
    assert isinstance(data._split_strategy, TGRABSplit)
    assert data._split_strategy == TGRABSplit.from_metadata(expected_meta)
    assert get_tgrab_metadata(data) == expected_meta
    train, val, test = data.split()
    assert int(train.time[0].item()) == 0
    assert int(train.time[-1].item()) == val_time - 1
    assert int(val.time[0].item()) == val_time
    assert int(val.time[-1].item()) == test_time - 1
    assert int(test.time[0].item()) == test_time
    assert int(test.time[-1].item()) == expected_T - 1

    # Total directed edge count is a multiple of 2 * total_periods * n
    total_periods = n_tr + n_val + n_test
    assert data.edge_index.shape[0] % (2 * total_periods * n) == 0

    # ER density check on a larger sample of patterns
    density_data = generate_periodicity_det(
        k=8,
        n=1,
        num_nodes=60,
        p=0.15,
        num_train_periods=1,
        num_val_periods=1,
        num_test_periods=1,
        undirected=False,
        seed=0,
    )
    density_by_t = _edges_by_timestamp(density_data)
    total_possible_pairs = 8 * (60 * 59 // 2)
    observed_edges = sum(len(density_by_t[t]) for t in range(8))
    emp_p = observed_edges / total_possible_pairs
    assert abs(emp_p - 0.15) < 0.02


# ---------------------------------------------------------------------------
# 5. Periodicity Stochastic
# ---------------------------------------------------------------------------


def test_periodicity_sto_balanced_communities_and_fresh_draws():
    # With p_in=1.0, p_out=0.0, each snapshot is a disjoint union of cliques
    # whose connected component sizes must be exactly [34, 33, 33] for N=100, c=3.
    clique_data = generate_periodicity_sto(
        k=2,
        n=1,
        num_nodes=100,
        num_communities=3,
        p_in=1.0,
        p_out=0.0,
        num_train_periods=1,
        num_val_periods=1,
        num_test_periods=1,
        seed=0,
    )
    by_t_clique = _edges_by_timestamp(clique_data)
    assert len(by_t_clique) == 6  # (1 + 1 + 1) * 2 * 1
    assert (clique_data.edge_index[:, 0] != clique_data.edge_index[:, 1]).all()

    for t in range(2):
        adj: dict[int, set[int]] = {u: set() for u in range(100)}
        for u, v in by_t_clique[t]:
            adj[u].add(v)
        visited: set[int] = set()
        comp_sizes: list[int] = []
        for node in range(100):
            if node in visited:
                continue
            comp: set[int] = set()
            queue = deque([node])
            visited.add(node)
            while queue:
                cur = queue.popleft()
                comp.add(cur)
                for nxt in adj[cur]:
                    if nxt not in visited:
                        visited.add(nxt)
                        queue.append(nxt)
            # Every component must be a full clique
            for member in comp:
                assert adj[member] == comp - {member}
            comp_sizes.append(len(comp))
        assert sorted(comp_sizes, reverse=True) == [34, 33, 33]

    # Stochastic draws: exact T, fresh draws differ, intra >> inter density
    k, n = 2, 2
    n_tr, n_val, n_test = 6, 2, 2
    expected_T = (n_tr + n_val + n_test) * k * n
    sto = generate_periodicity_sto(
        k=k,
        n=n,
        num_nodes=60,
        num_communities=3,
        p_in=0.9,
        p_out=0.01,
        num_train_periods=n_tr,
        num_val_periods=n_val,
        num_test_periods=n_test,
        undirected=False,
        seed=0,
    )
    by_t = _edges_by_timestamp(sto)
    assert len(by_t) == expected_T
    # Fresh draws within the same n-step block and across periods must differ
    assert by_t[0] != by_t[1]
    assert by_t[0] != by_t[k * n]

    # Recover pattern-0 intra vs inter pairs via frequency across all pattern-0 draws
    pattern0_steps = [t for t in range(expected_T) if (t // n) % k == 0]
    pair_counts: dict[tuple[int, int], int] = defaultdict(int)
    for t in pattern0_steps:
        for edge in by_t[t]:
            pair_counts[edge] += 1

    num_p0 = len(pattern0_steps)
    intra_rates = [c / num_p0 for c in pair_counts.values() if c / num_p0 > 0.5]
    total_pairs = 60 * 59 // 2
    # 3 blocks of 20 -> 3 * (20 * 19 / 2) = 570 intra pairs, 1200 inter pairs
    assert len(intra_rates) == 570
    mean_intra_density = float(np.mean(intra_rates))
    inter_edge_sum = sum(c for c in pair_counts.values() if c / num_p0 <= 0.5)
    mean_inter_density = inter_edge_sum / ((total_pairs - 570) * num_p0)
    assert mean_intra_density > 0.85
    assert mean_inter_density < 0.03
    assert mean_intra_density > 20 * mean_inter_density


# ---------------------------------------------------------------------------
# 6. Cause-and-Effect (transductive 3-way & inductive 4-way BUG-8.3 regression)
# ---------------------------------------------------------------------------


def test_cause_effect_exact_causality_and_default_split():
    lag = 4
    num_nodes = 25
    num_effect_steps = 50
    expected_T = num_effect_steps + lag

    data = generate_cause_effect(
        lag=lag,
        num_nodes=num_nodes,
        p=0.15,
        num_effect_steps=num_effect_steps,
        seed=0,
    )
    assert (data.edge_index[:, 0] != data.edge_index[:, 1]).all()

    by_t = _edges_by_timestamp(data)
    assert max(by_t.keys()) < expected_T

    # Check exact causal identity for every t in 0..T-1
    active_by_t: list[set[int]] = []
    for t in range(expected_T):
        edges_t = by_t.get(t, set())
        cause_edges = {(u, v) for u, v in edges_t if u != 0 and v != 0}
        effect_neighbors = {v for u, v in edges_t if u == 0}
        reverse_effect_neighbors = {u for u, v in edges_t if v == 0}
        assert effect_neighbors == reverse_effect_neighbors

        active_t = {u for u, v in cause_edges} | {v for u, v in cause_edges}
        active_by_t.append(active_t)

        if t < lag:
            assert effect_neighbors == set()
        else:
            assert effect_neighbors == active_by_t[t - lag]

    # Exact 80/10/10 default chronological split & TGRABSplit metadata
    val_steps = int(0.1 * expected_T)
    test_steps = int(0.1 * expected_T)
    train_steps = expected_T - val_steps - test_steps
    expected_meta = TGRABMetadata(
        task='cause_effect',
        num_nodes=num_nodes,
        num_snapshots=expected_T,
        split_names=('train', 'val', 'test'),
        split_bounds=(
            (0, train_steps),
            (train_steps, train_steps + val_steps),
            (train_steps + val_steps, expected_T),
        ),
        eval_start_times=(lag, train_steps, train_steps + val_steps),
        undirected=True,
        lag=lag,
        period_repeat=None,
    )
    assert isinstance(data._split_strategy, TGRABSplit)
    assert data._split_strategy == TGRABSplit.from_metadata(expected_meta)
    assert get_tgrab_metadata(data) == expected_meta
    train, val, test = data.split()
    assert int(train.time[-1].item()) < train_steps
    assert train_steps <= int(val.time[0].item())
    assert int(val.time[-1].item()) < train_steps + val_steps
    assert train_steps + val_steps <= int(test.time[0].item())


def test_cause_effect_inductive_four_way_no_transductive_leakage():
    # Regression for BUG-8.3: zero transductive node leakage in test_inductive
    # and exact lag-l causality after the l-step inductive warm-up.
    lag = 3
    num_nodes = 31  # 30 base nodes: 24 transductive (1..24), 6 inductive (25..30)
    num_effect_steps = 60
    expected_T = num_effect_steps + lag

    data = generate_cause_effect(
        lag=lag,
        num_nodes=num_nodes,
        p=0.15,
        num_effect_steps=num_effect_steps,
        val_ratio=0.1,
        test_ratio=0.1,
        test_inductive_ratio=0.2,
        test_inductive_node_ratio=0.2,
        p_inductive=0.4,
        seed=0,
    )
    assert isinstance(data._split_strategy, MultiTemporalSplit)
    assert isinstance(data._split_strategy, TGRABSplit)
    splits = data.split()
    assert len(splits) == 4
    train, val, test, test_inductive = splits

    val_steps = int(0.1 * expected_T)
    test_steps = int(0.1 * expected_T)
    ind_steps = int(0.2 * expected_T)
    train_steps = expected_T - val_steps - test_steps - ind_steps
    ind_start = train_steps + val_steps + test_steps
    expected_meta = TGRABMetadata(
        task='cause_effect',
        num_nodes=num_nodes,
        num_snapshots=expected_T,
        split_names=('train', 'val', 'test', 'test_inductive'),
        split_bounds=(
            (0, train_steps),
            (train_steps, train_steps + val_steps),
            (train_steps + val_steps, ind_start),
            (ind_start, expected_T),
        ),
        eval_start_times=(lag, train_steps, train_steps + val_steps, ind_start + lag),
        undirected=True,
        lag=lag,
        period_repeat=None,
    )
    assert data._split_strategy == TGRABSplit.from_metadata(expected_meta)
    assert data._split_strategy.split_times == (
        train_steps,
        train_steps + val_steps,
        ind_start,
    )
    assert data._split_strategy.split_names == (
        'train',
        'val',
        'test',
        'test_inductive',
    )
    assert get_tgrab_metadata(data) == expected_meta

    trans_pool = set(range(1, 25))
    ind_pool = set(range(25, 31))

    # Transductive splits never touch inductive nodes
    for split_part in (train, val, test):
        nodes_used = set(split_part.edge_index.reshape(-1).tolist()) - {0}
        assert nodes_used <= trans_pool
        assert nodes_used.isdisjoint(ind_pool)

    # Inductive split NEVER touches transductive nodes (neither cause nor effect!)
    ind_nodes_used = set(test_inductive.edge_index.reshape(-1).tolist()) - {0}
    assert ind_nodes_used <= ind_pool
    assert ind_nodes_used.isdisjoint(trans_pool)

    # Verify inductive warm-up and lag-l causality inside test_inductive
    ind_by_t = _edges_by_timestamp(test_inductive)
    ind_active_by_t: dict[int, set[int]] = {}
    for t in range(ind_start, expected_T):
        edges_t = ind_by_t.get(t, set())
        cause_edges = {(u, v) for u, v in edges_t if u != 0 and v != 0}
        effect_neighbors = {v for u, v in edges_t if u == 0}
        ind_active_by_t[t] = {u for u, v in cause_edges} | {v for u, v in cause_edges}

        if t - ind_start < lag:
            assert effect_neighbors == set()
        else:
            assert effect_neighbors == ind_active_by_t[t - lag]


# ---------------------------------------------------------------------------
# 7. Long-Range (Table 5 exact formula, disjoint paths, BUG-8.2 t=0 permutation)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ('lag', 'distance', 'num_paths', 'num_effect_steps'),
    [
        (1, 1, 3, 4000),  # Paper Table 5 exact entry: 48,006 edges
        (4, 2, 3, 40),
        (3, 4, 2, 30),
    ],
)
def test_long_range_exact_edge_count_formula(
    lag, distance, num_paths, num_effect_steps
):
    expected_undir_edges = (
        2 * num_paths * (distance * (num_effect_steps + lag) + num_effect_steps)
    )
    data = generate_long_range(
        lag=lag,
        distance=distance,
        num_paths=num_paths,
        num_nodes=102,
        num_effect_steps=num_effect_steps,
        seed=0,
    )
    assert data.edge_index.shape[0] == expected_undir_edges
    if (lag, distance, num_paths, num_effect_steps) == (1, 1, 3, 4000):
        assert data.edge_index.shape[0] == 48_006
        assert int(data.time[-1].item()) == 4000

    # undirected=False is exact half
    directed = generate_long_range(
        lag=lag,
        distance=distance,
        num_paths=num_paths,
        num_nodes=102,
        num_effect_steps=num_effect_steps,
        undirected=False,
        seed=0,
    )
    assert directed.edge_index.shape[0] == expected_undir_edges // 2


def test_long_range_disjoint_paths_causality_and_t0_randomization():
    lag, distance, num_paths = 3, 4, 3
    num_nodes = 30
    num_effect_steps = 25
    expected_T = num_effect_steps + lag

    data = generate_long_range(
        lag=lag,
        distance=distance,
        num_paths=num_paths,
        num_nodes=num_nodes,
        num_effect_steps=num_effect_steps,
        seed=0,
    )
    assert (data.edge_index[:, 0] != data.edge_index[:, 1]).all()

    by_t = _edges_by_timestamp(data)
    assert len(by_t) == expected_T

    endpoints_by_t: list[set[int]] = []
    for t in range(expected_T):
        edges_t = by_t[t]
        cause_adj: dict[int, set[int]] = defaultdict(set)
        effect_neighbors: set[int] = set()
        for u, v in edges_t:
            if u == 0:
                effect_neighbors.add(v)
            elif v == 0:
                continue
            else:
                cause_adj[u].add(v)

        # Node 1 has exactly P neighbors, each starting a simple path of length d
        starts = cause_adj[1]
        assert len(starts) == num_paths

        all_intermediate: set[int] = set()
        endpoints_t: set[int] = set()
        for first in starts:
            prev, curr = 1, first
            path_nodes = [curr]
            for _ in range(distance - 1):
                next_candidates = cause_adj[curr] - {prev}
                assert len(next_candidates) == 1
                prev, curr = curr, next(iter(next_candidates))
                path_nodes.append(curr)
            # Endpoint has degree 1 in cause graph (only its predecessor)
            assert cause_adj[curr] == {prev}
            assert len(path_nodes) == distance
            for node in path_nodes:
                assert 2 <= node < num_nodes
                assert node not in all_intermediate
                all_intermediate.add(node)
            endpoints_t.add(curr)

        assert len(all_intermediate) == num_paths * distance
        endpoints_by_t.append(endpoints_t)

        if t < lag:
            assert effect_neighbors == set()
        else:
            assert effect_neighbors == endpoints_by_t[t - lag]

    # Regression for BUG-8.2: t=0 paths must be randomly permuted across seeds
    data_seed1 = generate_long_range(
        lag=lag,
        distance=distance,
        num_paths=num_paths,
        num_nodes=num_nodes,
        num_effect_steps=num_effect_steps,
        seed=1,
    )
    assert _edges_by_timestamp(data)[0] != _edges_by_timestamp(data_seed1)[0]


# ---------------------------------------------------------------------------
# 8. Empty-snapshot handling (BUG-8.4 regression) & TGM DGraph/DataLoader API
# ---------------------------------------------------------------------------


def test_empty_snapshot_no_fake_self_loops_and_tgm_integration():
    # Low-p ER produces empty snapshots without injecting fake (0, 0) self-loops
    data = generate_cause_effect(
        lag=2, num_nodes=12, p=0.015, num_effect_steps=40, seed=0
    )
    # Regression for BUG-8.4: zero self-loops anywhere, especially no (0, 0)
    assert (data.edge_index[:, 0] != data.edge_index[:, 1]).all()

    unique_times = set(data.time[data.edge_mask].tolist())
    all_steps = set(range(42))
    missing_steps = all_steps - unique_times
    assert len(missing_steps) > 0  # confirm empty snapshots genuinely occurred

    dg = DGraph(data)
    assert dg.num_nodes <= 12
    assert dg.num_edge_events == data.edge_index.shape[0]
    assert dg.num_events == data.edge_index.shape[0]

    # Snapshot iteration with on_empty=None yields empty batches cleanly
    loader_keep_empty = DGDataLoader(dg, batch_size=1, batch_unit='s', on_empty=None)
    empty_count = 0
    non_empty_edges = 0
    for batch in loader_keep_empty:
        if batch.edge_src.numel() == 0:
            empty_count += 1
        else:
            non_empty_edges += batch.edge_src.numel()
    assert empty_count > 0
    assert non_empty_edges == data.edge_index.shape[0]

    # Snapshot iteration with on_empty='skip' skips empty batches cleanly
    loader_skip_empty = DGDataLoader(dg, batch_size=1, batch_unit='s', on_empty='skip')
    skipped_batches = list(loader_skip_empty)
    assert all(b.edge_src.numel() > 0 for b in skipped_batches)
    assert sum(b.edge_src.numel() for b in skipped_batches) == data.edge_index.shape[0]

    # Event-ordered CTDG iteration (batch_unit='r')
    loader_events = DGDataLoader(dg, batch_size=8, batch_unit='r')
    event_total = sum(b.edge_src.numel() for b in loader_events)
    assert event_total == data.edge_index.shape[0]

    # clone() and discretize() work cleanly on generated DGData
    cloned = data.clone()
    _assert_dg_data_equal(cloned, data)
    assert cloned.edge_index.data_ptr() != data.edge_index.data_ptr()

    coarsened = data.discretize(TimeDeltaDG('s', 2))
    assert coarsened.time_delta == TimeDeltaDG('s', 2)
    assert coarsened.edge_index.shape[0] <= data.edge_index.shape[0]


# ---------------------------------------------------------------------------
# 9. Evaluation utilities & TGRABEvaluator (including BUG-5 regression)
# ---------------------------------------------------------------------------


def test_get_tgrab_eval_pairs():
    n = 10
    for task in (
        'periodicity',
        'periodicity-det',
        'periodicity_sto',
        'tgrab-periodicity-det-k2-n4',
    ):
        src, dst = get_tgrab_eval_pairs(task, num_nodes=n)
        assert src.dtype == torch.int32
        assert dst.dtype == torch.int32
        assert src.shape == (n * (n - 1),)
        assert dst.shape == (n * (n - 1),)
        assert (src != dst).all()
        pairs = set(zip(src.tolist(), dst.tolist()))
        assert len(pairs) == n * (n - 1)

    for task in (
        'cause-effect',
        'cause_effect',
        'tgrab-cause-effect-l4',
        'long-range',
        'long_range',
        'tgrab-long-range-l2-d2',
    ):
        src, dst = get_tgrab_eval_pairs(task, num_nodes=n)
        assert src.dtype == torch.int32
        assert dst.dtype == torch.int32
        assert src.shape == (2 * (n - 1),)
        assert (src != dst).all()
        expected_pairs = {(0, v) for v in range(1, n)} | {(v, 0) for v in range(1, n)}
        assert set(zip(src.tolist(), dst.tolist())) == expected_pairs

    # undirected=False returns canonical u < v pairs
    p_src, p_dst = get_tgrab_eval_pairs('periodicity', num_nodes=n, undirected=False)
    assert p_src.shape == (n * (n - 1) // 2,)
    assert (p_src < p_dst).all()
    c_src, c_dst = get_tgrab_eval_pairs('cause-effect', num_nodes=n, undirected=False)
    assert c_src.shape == (n - 1,)
    assert set(zip(c_src.tolist(), c_dst.tolist())) == {(0, v) for v in range(1, n)}

    with pytest.raises(ValueError):
        get_tgrab_eval_pairs('unknown-task', num_nodes=10)
    with pytest.raises(ValueError):
        get_tgrab_eval_pairs(123, num_nodes=10)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        get_tgrab_eval_pairs('periodicity', num_nodes=1)
    with pytest.raises(TypeError):
        get_tgrab_eval_pairs('periodicity', num_nodes=True)


def test_build_tgrab_targets_exact_and_no_tensor_hashing_bug():
    # Regression for BUG-5: distinct tensor objects with equal integer values
    # must match reliably via vectorized 64-bit radix keys (not Python Tensor hashing).
    eval_src = torch.tensor([0, 0, 1, 2, 3], dtype=torch.int32)
    eval_dst = torch.tensor([1, 2, 0, 0, 4], dtype=torch.int32)
    pos_src = torch.tensor([0, 2, 0], dtype=torch.int32)  # includes duplicate (0, 2)
    pos_dst = torch.tensor([2, 0, 2], dtype=torch.int32)

    targets = build_tgrab_targets(eval_src, eval_dst, pos_src, pos_dst, num_nodes=5)
    assert targets.dtype == torch.float32
    torch.testing.assert_close(
        targets, torch.tensor([0.0, 1.0, 0.0, 1.0, 0.0], dtype=torch.float32)
    )

    # Large num_nodes (exceeding int32^0.5) must not overflow int64 radix key
    large_n = 100_000
    t_large = build_tgrab_targets(
        torch.tensor([99_999, 99_998], dtype=torch.int32),
        torch.tensor([99_998, 99_999], dtype=torch.int32),
        torch.tensor([99_999], dtype=torch.int32),
        torch.tensor([99_998], dtype=torch.int32),
        num_nodes=large_n,
    )
    torch.testing.assert_close(t_large, torch.tensor([1.0, 0.0], dtype=torch.float32))

    # Empty positive edges -> all zeros
    empty = torch.empty(0, dtype=torch.int32)
    zeros = build_tgrab_targets(eval_src, eval_dst, empty, empty, num_nodes=5)
    torch.testing.assert_close(zeros, torch.zeros(5, dtype=torch.float32))

    # Validation errors
    with pytest.raises(ValueError):
        build_tgrab_targets(eval_src, eval_dst[:2], pos_src, pos_dst, num_nodes=5)
    with pytest.raises(ValueError):
        build_tgrab_targets(eval_src, eval_dst, pos_src, pos_dst[:1], num_nodes=5)
    with pytest.raises(ValueError):
        build_tgrab_targets(
            eval_src.unsqueeze(0), eval_dst.unsqueeze(0), pos_src, pos_dst, num_nodes=5
        )
    with pytest.raises(ValueError):
        build_tgrab_targets(eval_src, eval_dst, pos_src, pos_dst, num_nodes=0)


def test_compute_tgrab_snapshot_metrics_and_zero_division():
    # Oracle predictions
    y_true = torch.tensor([1.0, 0.0, 1.0, 0.0])
    oracle = compute_tgrab_snapshot_metrics(y_true, y_true)
    assert oracle == {'f1': 1.0, 'precision': 1.0, 'recall': 1.0, 'accuracy': 1.0}

    # Exact manual TP=2, FP=1, FN=1, TN=1 (including boundary == 0.5)
    y_pred = torch.tensor([0.9, 0.5, 0.7, 0.2, 0.1])
    y_gt = torch.tensor([1.0, 1.0, 0.0, 1.0, 0.0])
    m = compute_tgrab_snapshot_metrics(y_pred, y_gt, threshold=0.5)
    assert pytest.approx(m['precision']) == 2 / 3
    assert pytest.approx(m['recall']) == 2 / 3
    assert pytest.approx(m['f1']) == 2 / 3
    assert pytest.approx(m['accuracy']) == 3 / 5

    # Zero-division edge cases
    all_zero = torch.zeros(4)
    all_one = torch.ones(4)
    m_zz = compute_tgrab_snapshot_metrics(all_zero, all_zero)
    assert m_zz == {'f1': 0.0, 'precision': 0.0, 'recall': 0.0, 'accuracy': 1.0}

    m_zo = compute_tgrab_snapshot_metrics(all_zero, all_one)
    assert m_zo == {'f1': 0.0, 'precision': 0.0, 'recall': 0.0, 'accuracy': 0.0}

    m_oz = compute_tgrab_snapshot_metrics(all_one, all_zero)
    assert m_oz == {'f1': 0.0, 'precision': 0.0, 'recall': 0.0, 'accuracy': 0.0}

    # Invalid inputs
    with pytest.raises(ValueError):
        compute_tgrab_snapshot_metrics(torch.empty(0), torch.empty(0))
    with pytest.raises(ValueError):
        compute_tgrab_snapshot_metrics(torch.zeros(3), torch.zeros(4))
    with pytest.raises(ValueError):
        compute_tgrab_snapshot_metrics(all_zero, all_zero, threshold=1.5)


@pytest.mark.parametrize('mode', ['det', 'sto'])
def test_single_pattern_has_no_change_points(mode):
    name = f'tgrab-periodicity-{mode}-k1-n2'
    data = load_tgrab(name, seed=0)
    meta = get_tgrab_metadata(data)
    assert meta.num_patterns == 1
    assert meta.period_repeat == 2
    for evaluator in (
        TGRABEvaluator.from_metadata(meta),
        TGRABEvaluator(name, meta.num_nodes, period_repeat=2),
    ):
        y = torch.ones(meta.num_nodes * (meta.num_nodes - 1))
        evaluator.update(y, y, timestamp=2)
        assert evaluator.compute()['f1'] == 1.0
        assert 'change_point_f1' not in evaluator.compute()


def test_tgrab_evaluator_oracle_change_points_and_reset():
    # End-to-end oracle evaluation on Periodicity deterministic
    n_repeat = 2
    data = generate_periodicity_det(
        k=2,
        n=n_repeat,
        num_nodes=10,
        p=0.4,
        num_train_periods=1,
        num_val_periods=1,
        num_test_periods=1,
        seed=0,
    )
    evaluator = TGRABEvaluator(
        task='tgrab-periodicity-det-k2-n2', num_nodes=10, period_repeat=n_repeat
    )
    assert evaluator.compute() == {
        'f1': 0.0,
        'precision': 0.0,
        'recall': 0.0,
        'accuracy': 0.0,
    }

    eval_src, eval_dst = evaluator.eval_pairs()
    by_t = _edges_by_timestamp(data)
    for t in sorted(by_t.keys()):
        edges = list(by_t[t])
        pos_src = torch.tensor([u for u, _ in edges], dtype=torch.int32)
        pos_dst = torch.tensor([v for _, v in edges], dtype=torch.int32)
        y_true = build_tgrab_targets(eval_src, eval_dst, pos_src, pos_dst, num_nodes=10)
        snap_metrics = evaluator.update(y_true, y_true, timestamp=t)
        assert snap_metrics['f1'] == 1.0

    results = evaluator.compute()
    assert results['f1'] == 1.0
    assert results['change_point_f1'] == 1.0

    # Verify change_point_f1 tracks ONLY timestamp > 0 and timestamp % n == 0
    evaluator.reset()
    assert evaluator.compute() == {
        'f1': 0.0,
        'precision': 0.0,
        'recall': 0.0,
        'accuracy': 0.0,
    }
    perfect = torch.tensor([1.0, 0.0])
    wrong = torch.tensor([0.0, 1.0])
    # t=0 (not a change point -> perfect), t=1 (not cp -> perfect),
    # t=2 (cp -> wrong, f1=0.0), t=3 (not cp -> perfect), t=4 (cp -> perfect, f1=1.0)
    evaluator.update(perfect, perfect, timestamp=0)
    evaluator.update(perfect, perfect, timestamp=1)
    evaluator.update(wrong, perfect, timestamp=2)
    evaluator.update(perfect, perfect, timestamp=3)
    evaluator.update(perfect, perfect, timestamp=4)
    res = evaluator.compute()
    assert pytest.approx(res['f1']) == 4 / 5
    assert pytest.approx(res['change_point_f1']) == 0.5

    # Without period_repeat, change_point_f1 is omitted
    ce_eval = TGRABEvaluator(task='cause-effect', num_nodes=10, undirected=False)
    ce_src, ce_dst = ce_eval.eval_pairs()
    assert ce_src.shape == (9,)
    assert (ce_src == 0).all()
    ce_eval.update(perfect, perfect, timestamp=2)
    assert 'change_point_f1' not in ce_eval.compute()

    # Invalid constructor arguments
    with pytest.raises(ValueError):
        TGRABEvaluator(task='bad-task', num_nodes=10)
    with pytest.raises(ValueError):
        TGRABEvaluator(task='periodicity', num_nodes=1)
    with pytest.raises(ValueError):
        TGRABEvaluator(task='periodicity', num_nodes=10, period_repeat=0)
    with pytest.raises(ValueError):
        TGRABEvaluator(task='periodicity', num_nodes=10, threshold=-0.1)


# ---------------------------------------------------------------------------
# 10. TGRABMetadata, TGRABSplit, slice_tgrab_splits, and Astra edge cases
# ---------------------------------------------------------------------------


def test_tgrab_metadata_validation_and_helpers():
    meta = TGRABMetadata(
        task='cause_effect',
        num_nodes=101,
        num_snapshots=100,
        split_names=('train', 'val', 'test'),
        split_bounds=((0, 80), (80, 90), (90, 100)),
        eval_start_times=(4, 80, 90),
        undirected=True,
        lag=4,
        period_repeat=None,
    )
    assert meta.bounds_for('train') == (0, 80)
    assert meta.bounds_for('val') == (80, 90)
    assert meta.bounds_for('test') == (90, 100)
    assert meta.eval_start_for('train') == 4
    assert meta.eval_start_for('val') == 80
    assert meta.eval_start_for('test') == 90

    with pytest.raises(KeyError):
        meta.bounds_for('test_inductive')
    with pytest.raises(KeyError):
        meta.eval_start_for('test_inductive')
    with pytest.raises(FrozenInstanceError):
        meta.num_nodes = 50  # type: ignore[misc]

    # Invalid metadata field validations
    base = dict(
        task='periodicity',
        num_nodes=10,
        num_snapshots=12,
        split_names=('train', 'val', 'test'),
        split_bounds=((0, 8), (8, 10), (10, 12)),
        eval_start_times=(0, 8, 10),
        undirected=True,
        lag=None,
        period_repeat=2,
    )
    with pytest.raises(ValueError):
        TGRABMetadata(**{**base, 'task': 'invalid'})  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        TGRABMetadata(**{**base, 'num_nodes': 1})  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        TGRABMetadata(**{**base, 'num_snapshots': 0})  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        TGRABMetadata(**{**base, 'undirected': 1})  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        TGRABMetadata(**{**base, 'lag': 0})  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        TGRABMetadata(**{**base, 'period_repeat': 0})  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        TGRABMetadata(**{**base, 'split_names': ()})  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        TGRABMetadata(**{**base, 'split_names': ['train', 'val', 'test']})  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        TGRABMetadata(**{**base, 'split_names': ('train', '', 'test')})  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        TGRABMetadata(**{**base, 'split_names': ('train', 'val', 'train')})  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        TGRABMetadata(**{**base, 'split_bounds': ((0, 8), (8, 12))})  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        TGRABMetadata(**{**base, 'eval_start_times': (0, 8)})  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        TGRABMetadata(
            **{**base, 'split_bounds': ((0, 8, 9), (8, 10), (10, 12))}  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError):
        TGRABMetadata(
            **{**base, 'split_bounds': ((1, 8), (8, 10), (10, 12))}  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError):
        TGRABMetadata(
            **{**base, 'split_bounds': ((0, 8), (8, 8), (8, 12))}  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError):
        TGRABMetadata(
            **{**base, 'eval_start_times': (8, 8, 10)}  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError):
        TGRABMetadata(
            **{**base, 'split_bounds': ((0, 8), (8, 10), (10, 11))}  # type: ignore[arg-type]
        )


def test_tgrab_split_validation_metadata_helpers_and_clone_override():
    data = generate_long_range(
        lag=2, distance=2, num_paths=2, num_nodes=14, num_effect_steps=20, seed=0
    )
    meta = get_tgrab_metadata(data)
    assert isinstance(data._split_strategy, TGRABSplit)
    assert isinstance(data._split_strategy, MultiTemporalSplit)

    # Direct TGRABSplit construction defaults split_names to meta.split_names
    expected_times = tuple(end for _, end in meta.split_bounds[:-1])
    direct = TGRABSplit(split_times=expected_times, metadata=meta)
    assert direct == data._split_strategy
    assert direct.split_names == meta.split_names
    assert direct.drop_empty is False

    # dataclasses.replace works cleanly
    dropped_strategy = replace(direct, drop_empty=True)
    assert dropped_strategy.drop_empty is True
    assert dropped_strategy.metadata == meta

    # Validation errors on TGRABSplit & TGRABSplit.from_metadata
    with pytest.raises(TypeError):
        TGRABSplit(split_times=expected_times, metadata='not-meta')  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        TGRABSplit.from_metadata('not-meta')  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        TGRABSplit(
            split_times=(expected_times[0] + 1, expected_times[1]), metadata=meta
        )
    with pytest.raises(ValueError):
        TGRABSplit(
            split_times=expected_times,
            split_names=('a', 'b', 'c'),
            metadata=meta,
        )

    # get_tgrab_metadata error paths
    with pytest.raises(TypeError):
        get_tgrab_metadata('not-dg-data')  # type: ignore[arg-type]
    raw = DGData.from_raw(
        edge_time=torch.LongTensor([0, 1, 2]),
        edge_index=torch.IntTensor([[0, 1], [1, 2], [2, 0]]),
    )
    with pytest.raises(ValueError):
        get_tgrab_metadata(raw)
    tr, _, _ = data.split()
    with pytest.raises(ValueError):
        get_tgrab_metadata(tr)

    # data.clone() preserves TGRABSplit & TGRABMetadata; custom split override works
    cloned = data.clone()
    assert isinstance(cloned._split_strategy, TGRABSplit)
    assert get_tgrab_metadata(cloned) == meta
    custom_splits = data.split(TemporalSplit(val_time=5, test_time=10))
    assert len(custom_splits) == 3

    # TGRABEvaluator.from_metadata error paths and undirected=False support
    with pytest.raises(TypeError):
        TGRABEvaluator.from_metadata('not-meta')  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        TGRABEvaluator.from_metadata(meta, threshold=1.5)
    ce_dir = generate_cause_effect(
        lag=2, num_nodes=12, p=0.25, num_effect_steps=20, undirected=False, seed=0
    )
    ce_eval = TGRABEvaluator.from_metadata(get_tgrab_metadata(ce_dir), threshold=0.3)
    assert ce_eval.task == 'cause_effect'
    assert ce_eval.num_nodes == 12
    assert ce_eval.undirected is False
    assert ce_eval.period_repeat is None
    assert ce_eval.threshold == 0.3
    c_src, _ = ce_eval.eval_pairs()
    assert c_src.numel() == 11


def test_eval_start_times_and_scheduled_snapshots_across_all_tasks():
    cases = [
        (
            generate_periodicity_det(
                k=2,
                n=3,
                num_nodes=16,
                p=0.25,
                num_train_periods=2,
                num_val_periods=1,
                num_test_periods=1,
                seed=0,
            ),
            'periodicity',
            24,
            ('train', 'val', 'test'),
            ((0, 12), (12, 18), (18, 24)),
            (0, 12, 18),
            None,
            3,
        ),
        (
            generate_periodicity_sto(
                k=2,
                n=2,
                num_nodes=16,
                p_in=0.8,
                p_out=0.05,
                num_train_periods=3,
                num_val_periods=1,
                num_test_periods=1,
                seed=0,
            ),
            'periodicity',
            20,
            ('train', 'val', 'test'),
            ((0, 12), (12, 16), (16, 20)),
            (0, 12, 16),
            None,
            2,
        ),
        (
            generate_cause_effect(
                lag=4, num_nodes=20, p=0.15, num_effect_steps=46, seed=0
            ),
            'cause_effect',
            50,
            ('train', 'val', 'test'),
            ((0, 40), (40, 45), (45, 50)),
            (4, 40, 45),
            4,
            None,
        ),
        (
            generate_cause_effect(
                lag=3,
                num_nodes=21,
                p=0.15,
                num_effect_steps=47,
                val_ratio=0.1,
                test_ratio=0.1,
                test_inductive_ratio=0.2,
                test_inductive_node_ratio=0.2,
                p_inductive=0.3,
                seed=0,
            ),
            'cause_effect',
            50,
            ('train', 'val', 'test', 'test_inductive'),
            ((0, 30), (30, 35), (35, 40), (40, 50)),
            (3, 30, 35, 43),
            3,
            None,
        ),
        (
            generate_long_range(
                lag=3,
                distance=2,
                num_paths=2,
                num_nodes=20,
                num_effect_steps=47,
                seed=0,
            ),
            'long_range',
            50,
            ('train', 'val', 'test'),
            ((0, 40), (40, 45), (45, 50)),
            (3, 40, 45),
            3,
            None,
        ),
    ]

    for (
        data,
        exp_task,
        exp_T,
        exp_names,
        exp_bounds,
        exp_eval_starts,
        exp_lag,
        exp_period_repeat,
    ) in cases:
        meta = get_tgrab_metadata(data)
        assert meta.task == exp_task
        assert meta.num_snapshots == exp_T
        assert meta.split_names == exp_names
        assert meta.split_bounds == exp_bounds
        assert meta.eval_start_times == exp_eval_starts
        assert meta.lag == exp_lag
        assert meta.period_repeat == exp_period_repeat

        splits = slice_tgrab_splits(data)
        assert tuple(splits.keys()) == exp_names
        total_snaps = 0
        total_edges = 0
        for name in exp_names:
            start, end = meta.bounds_for(name)
            dg_split = splits[name]
            assert dg_split.start_time == start
            assert dg_split.end_time == end - 1
            batches = list(
                DGDataLoader(dg_split, batch_size=1, batch_unit='s', on_empty=None)
            )
            assert len(batches) == end - start
            total_snaps += len(batches)
            total_edges += sum(b.edge_src.numel() for b in batches)
        assert total_snaps == exp_T
        assert total_edges == data.edge_index.shape[0]


def test_event_stream_on_bounded_tgrab_splits():
    data = generate_long_range(lag=4, distance=2, num_effect_steps=40)
    views = slice_tgrab_splits(data)
    for view, part in zip(views.values(), data.split()):
        batches = list(DGDataLoader(view, batch_size=24, batch_unit='r'))
        assert torch.equal(torch.cat([b.edge_time for b in batches]), part.time)
        edges = torch.cat(
            [torch.stack((b.edge_src, b.edge_dst), dim=1) for b in batches]
        )
        assert torch.equal(edges, part.edge_index)


def test_astra_sparse_inductive_scheduled_snapshots_and_empty_split():
    # (a) Sparse inductive regime with leading & trailing empty snapshots
    data = DGData.from_tgrab(
        'tgrab-cause-effect-l1',
        p=0.002,
        test_inductive_ratio=0.1,
        test_inductive_node_ratio=0.1,
        p_inductive=0.02,
        seed=0,
    )
    meta = get_tgrab_metadata(data)
    assert meta.num_snapshots == 4001
    assert meta.split_bounds == ((0, 2801), (2801, 3201), (3201, 3601), (3601, 4001))
    assert meta.eval_start_for('test_inductive') == 3602  # scheduled 3601 + lag(1)

    _, _, _, ind_data = data.split()
    assert int(ind_data.time[0].item()) == 3609
    assert int(ind_data.time[-1].item()) == 3998

    # Bounded slice preserves all 400 scheduled snapshots [3601, 4001), not 390
    splits = slice_tgrab_splits(data)
    ind_dg = splits['test_inductive']
    assert ind_dg.start_time == 3601
    assert ind_dg.end_time == 4000
    ind_batches = list(
        DGDataLoader(ind_dg, batch_size=1, batch_unit='s', on_empty=None)
    )
    assert len(ind_batches) == 400
    for idx, batch in enumerate(ind_batches):
        if batch.edge_src.numel() > 0:
            assert (batch.edge_time == 3601 + idx).all()
    assert sum(b.edge_src.numel() for b in ind_batches) == ind_data.edge_index.shape[0]

    # (b) Completely empty 4th split (p_inductive=0.0)
    empty_ind_data = DGData.from_tgrab(
        'tgrab-cause-effect-l1',
        p=0.002,
        test_inductive_ratio=0.1,
        test_inductive_node_ratio=0.1,
        p_inductive=0.0,
        seed=0,
    )
    empty_meta = get_tgrab_metadata(empty_ind_data)
    assert int(empty_ind_data.time.max().item()) < 3601

    # Default data.split() raises EmptyGraphError naming 'test_inductive'
    with pytest.raises(EmptyGraphError) as exc_info:
        empty_ind_data.split()
    assert 'test_inductive' in str(exc_info.value)
    assert '[3601, inf)' in str(exc_info.value)

    # Explicit drop_empty=True returns the 3 non-empty splits
    three_splits = empty_ind_data.split(
        TGRABSplit.from_metadata(empty_meta, drop_empty=True)
    )
    assert len(three_splits) == 3

    # Bounded slice yields 400 empty DGBatches without crashing
    empty_splits = slice_tgrab_splits(empty_ind_data)
    empty_ind_dg = empty_splits['test_inductive']
    assert empty_ind_dg.start_time == 3601
    assert empty_ind_dg.end_time == 4000
    assert empty_ind_dg.num_edge_events == 0
    empty_batches = list(
        DGDataLoader(empty_ind_dg, batch_size=1, batch_unit='s', on_empty=None)
    )
    assert len(empty_batches) == 400
    assert all(b.edge_src.numel() == 0 for b in empty_batches)
    assert (
        list(DGDataLoader(empty_ind_dg, batch_size=1, batch_unit='s', on_empty='skip'))
        == []
    )


def test_astra_configured_num_nodes_without_node_features():
    # (c) Isolated highest-ID node with include_node_features=False:
    # data.num_nodes == 99 (max observed ID + 1), while metadata.num_nodes == 100
    data = DGData.from_tgrab(
        'tgrab-periodicity-det-k2-n1', seed=10, include_node_features=False
    )
    assert data.static_node_x is None
    assert data.num_nodes == 99

    meta = get_tgrab_metadata(data)
    assert meta.num_nodes == 100
    assert meta.period_repeat == 1

    evaluator = TGRABEvaluator.from_metadata(meta)
    assert evaluator.task == 'periodicity'
    assert evaluator.num_nodes == 100
    assert evaluator.period_repeat == 1
    assert evaluator.undirected is True

    eval_src, eval_dst = evaluator.eval_pairs()
    assert eval_src.numel() == 9900
    assert eval_dst.numel() == 9900
