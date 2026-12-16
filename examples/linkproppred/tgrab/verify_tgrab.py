"""Fast, zero-ML-training correctness verification script for the T-GRAB benchmark.

Run via:
    uv run python examples/linkproppred/tgrab/verify_tgrab.py

Verifies:
1. Exact Table 5 deterministic edge counts and shapes for Long-Range tasks.
2. Tables 1, 3, 4, and Appendix E.2 shapes, split boundaries, and statistical
   edge-count alignment across all 4 T-GRAB task families.
3. Mathematical invariants (exact periodicity repetition, SBM intra/inter
   density separation, lag-l causal identity, zero inductive leakage, exact
   P vertex-disjoint length-d paths, t=0 permutation, zero fake self-loops).
4. End-to-end TGM integration (`DGData.from_tgrab` -> `get_tgrab_metadata` ->
   `slice_tgrab_splits` -> `DGDataLoader` in DTDG `'s'` and CTDG `'r'` modes ->
   `TGRABEvaluator.from_metadata`) with zero `UserWarning`s, exact scheduled
   snapshot counts, and exact oracle F1 == 1.0.
5. Scheduled time bounds & empty-split identity (`EmptyGraphError` on
   `data.split()`, exact 400/400 bounded snapshots via `slice_tgrab_splits`).
6. Inductive warm-up exclusion & independent pure-Python-set online EdgeBank
   reference verification on `tgrab-cause-effect-l256` (169 eligible snapshots).
7. Configured `num_nodes` preservation via `TGRABMetadata` when
   `include_node_features=False` and high-ID nodes are isolated.
"""

from __future__ import annotations

import math
import sys
import time
import warnings
from typing import Dict, List, Set, Tuple

import numpy as np
import torch

from tgm import DGraph
from tgm.data import DGData, DGDataLoader, TGRABSplit
from tgm.data.tgrab import (
    TGRABEvaluator,
    build_tgrab_targets,
    generate_cause_effect,
    generate_long_range,
    generate_periodicity_det,
    generate_periodicity_sto,
    get_tgrab_metadata,
    slice_tgrab_splits,
)
from tgm.exceptions import EmptyGraphError
from tgm.nn import EdgeBankPredictor

# Exact Table 5 directed (undirected=True) edge counts for LR_3(l, d), T = 4000 + l.
PAPER_TABLE_5_EDGES: Dict[Tuple[int, int], int] = {
    (1, 1): 48_006,
    (1, 2): 72_012,
    (1, 4): 120_024,
    (1, 8): 216_048,
    (1, 16): 408_096,
    (4, 1): 48_024,
    (4, 2): 72_048,
    (4, 4): 120_096,
    (4, 8): 216_192,
    (4, 16): 408_384,
    (16, 1): 48_096,
    (16, 2): 72_192,
    (16, 4): 120_384,
    (16, 8): 216_768,
    (16, 16): 409_536,
    (32, 1): 48_192,
    (32, 2): 72_384,
    (32, 4): 120_768,
    (32, 8): 217_536,
    (32, 16): 411_072,
}


def _num_nodes(data: DGData) -> int:
    return get_tgrab_metadata(data).num_nodes


def _snapshot_edge_sets(data: DGData) -> Dict[int, Set[Tuple[int, int]]]:
    """Group undirected edges (u < v) by integer snapshot timestamp."""
    times = data.time[data.edge_mask].numpy()
    edges = data.edge_index.numpy()
    by_t: Dict[int, Set[Tuple[int, int]]] = {}
    for (u, v), t in zip(edges, times):
        u_i, v_i, t_i = int(u), int(v), int(t)
        assert u_i != v_i, f'Found unexpected self-loop ({u_i}, {v_i}) at t={t_i}'
        if u_i < v_i:
            by_t.setdefault(t_i, set()).add((u_i, v_i))
    return by_t


def _assert_no_self_loops(data: DGData, label: str) -> None:
    src = data.edge_index[:, 0]
    dst = data.edge_index[:, 1]
    assert not bool((src == dst).any()), f'{label}: found fake self-loops'


def verify_table5_long_range() -> str:
    """Verify exact Table 5 edge counts, N=102, T=4000+l, and 80/10/10 splits."""
    for (lag, dist), expected_edges in PAPER_TABLE_5_EDGES.items():
        name = f'tgrab-long-range-l{lag}-d{dist}'
        data = DGData.from_tgrab(name, seed=0)
        _assert_no_self_loops(data, name)

        expected_t = 4000 + lag
        assert _num_nodes(data) == 102, (
            f'{name}: expected N=102, got {_num_nodes(data)}'
        )
        assert int(data.edge_index.shape[0]) == expected_edges, (
            f'{name}: expected {expected_edges} edges, got {data.edge_index.shape[0]}'
        )
        edge_times = data.time[data.edge_mask]
        assert int(edge_times.min()) == 0
        assert int(edge_times.max()) == expected_t - 1

        # Verify 80/10/10 split strategy boundaries and metadata
        assert isinstance(data._split_strategy, TGRABSplit)
        meta = get_tgrab_metadata(data)
        val_steps = int(0.1 * expected_t)
        test_steps = int(0.1 * expected_t)
        train_steps = expected_t - val_steps - test_steps
        assert meta.num_snapshots == expected_t
        assert meta.split_names == ('train', 'val', 'test')
        assert meta.split_bounds == (
            (0, train_steps),
            (train_steps, train_steps + val_steps),
            (train_steps + val_steps, expected_t),
        )
        assert meta.eval_start_times == (lag, train_steps, train_steps + val_steps)
        assert data._split_strategy.split_times == (
            train_steps,
            train_steps + val_steps,
        )

    return f'All {len(PAPER_TABLE_5_EDGES)}/20 Table 5 (l, d) configs exact match'


def verify_table3_and_app_e2_periodicity() -> str:
    """Verify Table 3 deterministic and Appendix E.2 stochastic periodicity stats."""
    # Table 3 deterministic periodicity: N=100, T=48*k*n, E multiple of 96*n, E[E]=4752*k*n
    det_configs = [(2, 1), (2, 4), (8, 1), (16, 1)]
    for k, n in det_configs:
        name = f'tgrab-periodicity-det-k{k}-n{n}'
        data = DGData.from_tgrab(name, seed=42)
        _assert_no_self_loops(data, name)

        expected_t = 48 * k * n
        num_edges = int(data.edge_index.shape[0])
        assert _num_nodes(data) == 100
        assert num_edges % (96 * n) == 0, (
            f'{name}: {num_edges} not divisible by {96 * n}'
        )
        assert isinstance(data._split_strategy, TGRABSplit)
        meta = get_tgrab_metadata(data)
        assert meta.period_repeat == n
        assert meta.split_bounds == (
            (0, 40 * k * n),
            (40 * k * n, 44 * k * n),
            (44 * k * n, expected_t),
        )
        assert meta.eval_start_times == (0, 40 * k * n, 44 * k * n)
        assert data._split_strategy.split_times == (40 * k * n, 44 * k * n)

        expected_mean = 4752.0 * k * n
        expected_sd = 672.0 * n * math.sqrt(k)
        assert abs(num_edges - expected_mean) <= 5.0 * expected_sd, (
            f'{name}: edges={num_edges} outside 5 sigma of {expected_mean:.1f}'
        )

        train_d, val_d, test_d = data.split()
        assert int(train_d.time[train_d.edge_mask].max()) < 40 * k * n
        assert int(val_d.time[val_d.edge_mask].min()) >= 40 * k * n
        assert int(val_d.time[val_d.edge_mask].max()) < 44 * k * n
        assert int(test_d.time[test_d.edge_mask].min()) >= 44 * k * n
        assert int(test_d.time[test_d.edge_mask].max()) == expected_t - 1

    # App E.2 stochastic periodicity: 3 blocks [34, 33, 33] -> 1617 intra, 3333 inter
    sto_configs = [
        (2, 1, 0.9, 2977.26, 26.72),
        (4, 1, 0.5, 1683.66, 41.82),
    ]
    for k, n, p_in, mean_per_step, sd_coeff in sto_configs:
        name = f'tgrab-periodicity-sto-k{k}-n{n}-p{p_in}'
        data = DGData.from_tgrab(name, seed=42)
        _assert_no_self_loops(data, name)

        expected_t = 48 * k * n
        num_edges = int(data.edge_index.shape[0])
        assert _num_nodes(data) == 100
        assert isinstance(data._split_strategy, TGRABSplit)
        meta = get_tgrab_metadata(data)
        assert meta.period_repeat == n
        assert meta.split_bounds == (
            (0, 40 * k * n),
            (40 * k * n, 44 * k * n),
            (44 * k * n, expected_t),
        )
        assert meta.eval_start_times == (0, 40 * k * n, 44 * k * n)
        assert data._split_strategy.split_times == (40 * k * n, 44 * k * n)

        expected_mean = mean_per_step * expected_t
        expected_sd = sd_coeff * math.sqrt(expected_t)
        assert abs(num_edges - expected_mean) <= 5.0 * expected_sd, (
            f'{name}: edges={num_edges} outside 5 sigma of {expected_mean:.1f}'
        )

    return '4 Table 3 det + 2 App E.2 sto configs within 5 sigma & exact splits'


def verify_table4_cause_effect() -> str:
    """Verify Table 4 transductive and inductive Cause-and-Effect shapes & counts."""
    # Canonical transductive (paper text: N=101, p=0.01, 80/10/10)
    for lag in (1, 16):
        name = f'tgrab-cause-effect-l{lag}'
        data = DGData.from_tgrab(name, seed=7)
        _assert_no_self_loops(data, name)

        expected_t = 4000 + lag
        num_edges = int(data.edge_index.shape[0])
        assert _num_nodes(data) == 101
        assert isinstance(data._split_strategy, TGRABSplit)
        meta = get_tgrab_metadata(data)
        assert meta.num_snapshots == expected_t
        assert meta.split_names == ('train', 'val', 'test')
        train_d, val_d, test_d = data.split()
        assert len((train_d, val_d, test_d)) == 3
        expected_mean = 900_242 + 99 * lag
        assert abs(num_edges - expected_mean) / expected_mean < 0.03, (
            f'{name}: edges={num_edges} diverged from {expected_mean}'
        )

    # Table 4 inductive configuration (p=0.002, 70/10/10/10, 90 trans + 10 ind, p_ind=0.02)
    for lag in (1, 64):
        name = f'tgrab-cause-effect-l{lag}'
        data = DGData.from_tgrab(
            name,
            p=0.002,
            test_inductive_ratio=0.1,
            test_inductive_node_ratio=0.1,
            p_inductive=0.02,
            seed=7,
        )
        _assert_no_self_loops(data, name)

        expected_t = 4000 + lag
        num_edges = int(data.edge_index.shape[0])
        assert _num_nodes(data) == 101
        assert isinstance(data._split_strategy, TGRABSplit)
        meta = get_tgrab_metadata(data)
        assert meta.num_snapshots == expected_t
        assert meta.split_names == ('train', 'val', 'test', 'test_inductive')
        splits = data.split()
        assert len(splits) == 4, f'Expected 4 splits, got {len(splits)}'

        # Clean analytical expectation:
        # T_tr = T - int(0.1*T), T_ind = int(0.1*T)
        t_ind = int(0.1 * expected_t)
        t_tr = expected_t - t_ind
        expected_clean = (
            16.02 * t_tr + 29.38 * (t_tr - lag) + 1.80 * t_ind + 3.32 * (t_ind - lag)
        )
        assert abs(num_edges - expected_clean) / expected_clean < 0.05, (
            f'{name} (inductive): edges={num_edges} diverged from {expected_clean:.0f}'
        )

    return 'Transductive (3-way) & Table 4 inductive (4-way) splits & counts aligned'


def verify_periodicity_invariants() -> str:
    """Verify exact deterministic repetition and stochastic SBM density separation."""
    # Deterministic repetition invariant: E_t == E_{t'} iff (t // n) % k == (t' // n) % k
    k, n = 4, 3
    det = generate_periodicity_det(
        k=k,
        n=n,
        num_nodes=60,
        p=0.05,
        num_train_periods=4,
        num_val_periods=1,
        num_test_periods=1,
        seed=11,
    )
    _assert_no_self_loops(det, 'periodicity-det invariant')
    snaps = _snapshot_edge_sets(det)
    total_steps = 6 * k * n
    canonical = {p_idx: snaps.get(p_idx * n, set()) for p_idx in range(k)}
    for t in range(total_steps):
        p_idx = (t // n) % k
        assert snaps.get(t, set()) == canonical[p_idx], (
            f'Periodicity det mismatch at t={t} (pattern {p_idx})'
        )

    # Stochastic SBM invariant: fresh draws per step & clear intra vs inter density gap
    num_nodes = 100
    sto = generate_periodicity_sto(
        k=2,
        n=1,
        num_nodes=num_nodes,
        num_communities=3,
        p_in=0.9,
        p_out=0.01,
        num_train_periods=20,
        num_val_periods=2,
        num_test_periods=2,
        seed=13,
    )
    _assert_no_self_loops(sto, 'periodicity-sto invariant')
    sto_snaps = _snapshot_edge_sets(sto)
    # Two snapshots from same pattern index 0 must not be identical copies
    assert sto_snaps[0] != sto_snaps[2], 'Stochastic periodicity reused static snapshot'

    # Aggregate empirical pair frequencies across pattern 0 (even timestamps)
    even_steps = list(range(0, 48, 2))
    counts = np.zeros((num_nodes, num_nodes), dtype=np.int32)
    for t in even_steps:
        for u, v in sto_snaps.get(t, set()):
            counts[u, v] += 1
    tri_u, tri_v = np.triu_indices(num_nodes, k=1)
    freqs = counts[tri_u, tri_v] / float(len(even_steps))
    intra_mask = freqs > 0.5
    inter_mask = ~intra_mask
    # Exact 3-block [34, 33, 33] partition has 1617 intra pairs and 3333 inter pairs
    assert int(intra_mask.sum()) == 1617, (
        f'Expected 1617 intra pairs, got {intra_mask.sum()}'
    )
    assert int(inter_mask.sum()) == 3333, (
        f'Expected 3333 inter pairs, got {inter_mask.sum()}'
    )
    intra_density = float(freqs[intra_mask].mean())
    inter_density = float(freqs[inter_mask].mean())
    assert intra_density > 0.85 and inter_density < 0.05, (
        f'Unexpected SBM densities: intra={intra_density:.3f}, inter={inter_density:.3f}'
    )

    return (
        f'Exact det cycle (k={k}, n={n}); sto SBM 1617/3333 blocks '
        f'(p_in={intra_density:.2f}, p_out={inter_density:.3f})'
    )


def verify_cause_effect_invariants() -> str:
    """Verify lag-l causal identity, zero inductive leakage, and empty-snapshot safety."""
    lag = 4
    num_effect_steps = 200
    total_steps = num_effect_steps + lag

    # 1) Transductive exact lag-l causal identity
    ce_trans = generate_cause_effect(
        lag=lag,
        num_nodes=51,
        p=0.02,
        num_effect_steps=num_effect_steps,
        seed=21,
    )
    _assert_no_self_loops(ce_trans, 'cause-effect transductive')
    snaps = _snapshot_edge_sets(ce_trans)
    active_by_t: Dict[int, Set[int]] = {}
    for t in range(total_steps):
        edges_t = snaps.get(t, set())
        cause_edges = [(u, v) for u, v in edges_t if u > 0 and v > 0]
        effect_nodes = {v for u, v in edges_t if u == 0}
        active_t: Set[int] = set()
        for u, v in cause_edges:
            active_t.add(u)
            active_t.add(v)
        active_by_t[t] = active_t

        expected_effect = active_by_t[t - lag] if t >= lag else set()
        assert effect_nodes == expected_effect, (
            f'Transductive lag-{lag} mismatch at t={t}: '
            f'got {effect_nodes}, expected {expected_effect}'
        )

    # 2) Inductive zero-leakage & causal reset at inductive boundary
    ce_ind = generate_cause_effect(
        lag=lag,
        num_nodes=101,
        p=0.002,
        num_effect_steps=400,
        val_ratio=0.1,
        test_ratio=0.1,
        test_inductive_ratio=0.1,
        test_inductive_node_ratio=0.1,
        p_inductive=0.05,
        seed=23,
    )
    _assert_no_self_loops(ce_ind, 'cause-effect inductive')
    assert isinstance(ce_ind._split_strategy, TGRABSplit)
    ind_start = get_tgrab_metadata(ce_ind).bounds_for('test_inductive')[0]
    ind_snaps = _snapshot_edge_sets(ce_ind)
    trans_pool = set(range(1, 91))
    ind_pool = set(range(91, 101))
    ind_active: Dict[int, Set[int]] = {}
    for t in range(400 + lag):
        edges_t = ind_snaps.get(t, set())
        cause_edges = [(u, v) for u, v in edges_t if u > 0 and v > 0]
        effect_nodes = {v for u, v in edges_t if u == 0}
        active_t = set()
        for u, v in cause_edges:
            active_t.add(u)
            active_t.add(v)
        ind_active[t] = active_t

        if t < ind_start:
            assert active_t.issubset(trans_pool), (
                f'Inductive node leaked before split at t={t}'
            )
            assert effect_nodes.issubset(trans_pool)
            expected_effect = ind_active[t - lag] if t >= lag else set()
        else:
            assert active_t.issubset(ind_pool), (
                f'Transductive cause node leaked at t={t}'
            )
            assert effect_nodes.issubset(ind_pool), (
                f'Transductive effect node leaked into inductive split at t={t}'
            )
            expected_effect = ind_active[t - lag] if (t - ind_start) >= lag else set()
        assert effect_nodes == expected_effect, f'Inductive lag-{lag} mismatch at t={t}'

    # 3) Sparse empty-snapshot check: verify empty snapshots occur with zero fake (0, 0) loops
    ce_sparse = generate_cause_effect(
        lag=2,
        num_nodes=41,
        p=0.0005,
        num_effect_steps=200,
        seed=29,
    )
    _assert_no_self_loops(ce_sparse, 'cause-effect sparse')
    unique_t = int(torch.unique(ce_sparse.time[ce_sparse.edge_mask]).numel())
    assert unique_t < 202, 'Expected at least one empty snapshot in sparse draw'

    return 'Exact lag-4 identity, 0 transductive leakage, 0 fake (0,0) self-loops'


def verify_long_range_invariants() -> str:
    """Verify P disjoint length-d paths, t=0 permutation, and lag-l endpoint identity."""
    lag, dist, num_paths, num_nodes = 4, 4, 3, 102
    num_effect_steps = 150
    total_steps = num_effect_steps + lag

    lr = generate_long_range(
        lag=lag,
        distance=dist,
        num_paths=num_paths,
        num_nodes=num_nodes,
        num_effect_steps=num_effect_steps,
        seed=31,
    )
    _assert_no_self_loops(lr, 'long-range invariant')
    snaps = _snapshot_edge_sets(lr)
    endpoints_by_t: Dict[int, Set[int]] = {}

    for t in range(total_steps):
        edges_t = snaps.get(t, set())
        cause_edges = [(u, v) for u, v in edges_t if u > 0 and v > 0]
        effect_nodes = {v for u, v in edges_t if u == 0}
        assert len(cause_edges) == num_paths * dist

        adj: Dict[int, List[int]] = {}
        for u, v in cause_edges:
            adj.setdefault(u, []).append(v)
            adj.setdefault(v, []).append(u)

        # Source node 1 must have exact degree P
        assert 1 in adj and len(adj[1]) == num_paths
        visited: Set[int] = {1}
        endpoints_t: Set[int] = set()
        for first_hop in adj[1]:
            prev, curr = 1, first_hop
            assert curr not in visited
            visited.add(curr)
            for _step in range(dist - 1):
                nbrs = [w for w in adj[curr] if w != prev]
                assert len(nbrs) == 1, (
                    f'Path branched/ended early at t={t}, node={curr}'
                )
                nxt = nbrs[0]
                assert nxt not in visited, f'Paths not vertex-disjoint at t={t}'
                visited.add(nxt)
                prev, curr = curr, nxt
            assert len(adj[curr]) == 1, f'Endpoint degree != 1 at t={t}, node={curr}'
            endpoints_t.add(curr)

        assert len(visited) == 1 + num_paths * dist
        endpoints_by_t[t] = endpoints_t

        if t == 0:
            # Verify t=0 is genuinely permuted (not fixed sequential [2..2+P*d-1])
            sequential = set(range(2, 2 + num_paths * dist))
            assert (visited - {1}) != sequential, (
                't=0 intermediate nodes were not permuted'
            )

        expected_effect = endpoints_by_t[t - lag] if t >= lag else set()
        assert effect_nodes == expected_effect, (
            f'Long-range lag-{lag} endpoint mismatch at t={t}: '
            f'got {effect_nodes}, expected {expected_effect}'
        )

    return f'Exact {num_paths} disjoint length-{dist} paths, t=0 permuted, exact lag-{lag} endpoints'


def verify_tgm_e2e_and_oracle() -> str:
    """Verify DGData -> metadata -> slice_tgrab_splits -> loaders -> TGRABEvaluator."""
    cases = [
        ('tgrab-periodicity-det-k2-n2', {'seed': 0}, 2),
        ('tgrab-periodicity-sto-k2-n1-p0.9', {'seed': 0}, 1),
        ('tgrab-cause-effect-l4', {'num_effect_steps': 200, 'seed': 0}, None),
        ('tgrab-long-range-l4-d2', {'num_effect_steps': 200, 'seed': 0}, None),
    ]

    for name, kwargs, period_repeat in cases:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always', UserWarning)
            full_data = DGData.from_tgrab(name, **kwargs)
            user_warnings = [w for w in caught if issubclass(w.category, UserWarning)]
            assert not user_warnings, (
                f'{name}: unexpected UserWarning: {user_warnings[0].message}'
            )

        assert full_data.edge_index.dtype == torch.int32
        assert full_data.time.dtype == torch.int64
        assert full_data.edge_x is not None and full_data.edge_x.dtype == torch.float32
        assert (
            full_data.static_node_x is not None
            and full_data.static_node_x.dtype == torch.float32
        )

        meta = get_tgrab_metadata(full_data)
        assert meta.period_repeat == period_repeat
        num_nodes = meta.num_nodes
        splits = slice_tgrab_splits(full_data)
        test_dg = splits['test']
        test_start, test_end = meta.bounds_for('test')
        expected_snapshots = test_end - test_start
        assert test_dg.start_time == test_start
        assert test_dg.end_time == test_end - 1

        # 1) CTDG event-based loader ('r') on materialized DGData split
        _, _, test_data = full_data.split()
        test_ctdg = DGraph(test_data)
        ctdg_loader = DGDataLoader(test_ctdg, batch_size=200, batch_unit='r')
        ctdg_edges = sum(int(batch.edge_src.numel()) for batch in ctdg_loader)
        assert ctdg_edges == test_ctdg.num_edge_events == test_dg.num_edge_events, (
            f'{name}: CTDG loader edge count mismatch'
        )

        # 2) DTDG snapshot-based loader ('s', on_empty=None) + Oracle & Zero evaluators
        dtdg_loader = DGDataLoader(test_dg, batch_size=1, batch_unit='s', on_empty=None)
        oracle_eval = TGRABEvaluator.from_metadata(meta)
        zero_eval = TGRABEvaluator.from_metadata(meta)
        eval_src, eval_dst = oracle_eval.eval_pairs()
        eval_start = meta.eval_start_for('test')

        dtdg_edges = 0
        snapshot_count = 0
        scored_count = 0
        for timestamp, batch in enumerate(dtdg_loader, start=test_start):
            snapshot_count += 1
            if batch.edge_src.numel() > 0:
                assert bool((batch.edge_time == timestamp).all()), (
                    f'{name}: batch edge_time mismatch at t={timestamp}'
                )
            dtdg_edges += int(batch.edge_src.numel())
            if timestamp >= eval_start:
                y_true = build_tgrab_targets(
                    eval_src, eval_dst, batch.edge_src, batch.edge_dst, num_nodes
                )
                oracle_eval.update(y_true, y_true, timestamp=timestamp)
                zero_eval.update(torch.zeros_like(y_true), y_true, timestamp=timestamp)
                scored_count += 1

        assert snapshot_count == expected_snapshots, (
            f'{name}: expected {expected_snapshots} snapshots, got {snapshot_count}'
        )
        assert scored_count == test_end - eval_start, (
            f'{name}: expected {test_end - eval_start} scored snapshots, got {scored_count}'
        )
        assert dtdg_edges == test_dg.num_edge_events, (
            f'{name}: DTDG loader edge count mismatch'
        )

        oracle_metrics = oracle_eval.compute()
        zero_metrics = zero_eval.compute()
        assert oracle_metrics['f1'] == 1.0, f'{name}: oracle F1={oracle_metrics["f1"]}'
        assert oracle_metrics['precision'] == 1.0
        assert oracle_metrics['recall'] == 1.0
        assert oracle_metrics['accuracy'] == 1.0
        assert zero_metrics['f1'] == 0.0, (
            f'{name}: zero-predictor F1={zero_metrics["f1"]}'
        )
        if period_repeat is not None:
            assert oracle_metrics.get('change_point_f1') == 1.0, (
                f'{name}: oracle change_point_f1={oracle_metrics.get("change_point_f1")}'
            )

    return '4 families: 0 warnings, exact scheduled snapshots & edges, oracle F1=1.0'


def verify_scheduled_bounds_and_empty_split() -> str:
    """Verify exact scheduled snapshot bounds and empty-split identity."""
    ind_kwargs = {
        'p': 0.002,
        'test_inductive_ratio': 0.1,
        'test_inductive_node_ratio': 0.1,
        'p_inductive': 0.02,
        'seed': 0,
    }
    data = DGData.from_tgrab('tgrab-cause-effect-l1', **ind_kwargs)
    meta = get_tgrab_metadata(data)
    assert meta.bounds_for('test_inductive') == (3601, 4001)
    assert meta.eval_start_for('test_inductive') == 3602

    ind_dg = slice_tgrab_splits(data)['test_inductive']
    assert ind_dg.start_time == 3601 and ind_dg.end_time == 4000
    ind_loader = DGDataLoader(ind_dg, batch_size=1, batch_unit='s', on_empty=None)
    seen_ts: List[int] = []
    for timestamp, batch in enumerate(ind_loader, start=3601):
        seen_ts.append(timestamp)
        if batch.edge_src.numel() > 0:
            assert bool((batch.edge_time == timestamp).all())
    assert len(seen_ts) == 400 and seen_ts[0] == 3601 and seen_ts[-1] == 4000

    # Empty inductive split: data.split() raises EmptyGraphError naming 'test_inductive',
    # while slice_tgrab_splits() cleanly yields 400 empty snapshots over [3601, 4001).
    empty_data = DGData.from_tgrab(
        'tgrab-cause-effect-l1', **{**ind_kwargs, 'p_inductive': 0.0}
    )
    raised_empty = False
    try:
        empty_data.split()
    except EmptyGraphError as exc:
        raised_empty = True
        assert 'test_inductive' in str(exc), (
            f"EmptyGraphError did not name 'test_inductive': {exc}"
        )
    assert raised_empty, 'Expected EmptyGraphError on empty test_inductive split'

    empty_ind_dg = slice_tgrab_splits(empty_data)['test_inductive']
    assert empty_ind_dg.start_time == 3601 and empty_ind_dg.end_time == 4000
    assert empty_ind_dg.num_edge_events == 0
    empty_loader = DGDataLoader(
        empty_ind_dg, batch_size=1, batch_unit='s', on_empty=None
    )
    empty_batches = list(empty_loader)
    assert len(empty_batches) == 400
    assert all(int(b.edge_src.numel()) == 0 for b in empty_batches)

    return '400/400 scheduled [3601,4001); p_ind=0 raises EmptyGraphError & slices 400 empty'


def verify_inductive_warmup_and_edgebank_reference() -> str:
    """Verify inductive lag-256 warm-up exclusion vs independent Python-set EdgeBank."""
    data = DGData.from_tgrab(
        'tgrab-cause-effect-l256',
        p=0.002,
        test_inductive_ratio=0.1,
        test_inductive_node_ratio=0.1,
        p_inductive=0.02,
        seed=0,
    )
    meta = get_tgrab_metadata(data)
    ind_start, ind_end = meta.bounds_for('test_inductive')
    eval_start = meta.eval_start_for('test_inductive')
    assert (ind_start, ind_end) == (3831, 4256)
    assert eval_start == 3831 + 256
    assert ind_end - eval_start == 169

    splits = slice_tgrab_splits(data)
    train_batch = splits['train'].materialize(materialize_features=False)
    model = EdgeBankPredictor(
        train_batch.edge_src,
        train_batch.edge_dst,
        train_batch.edge_time,
        N=meta.num_nodes,
        memory_mode='unlimited',
    )

    # Online memory updates across val and test before test_inductive
    for split_name in ('val', 'test'):
        loader = DGDataLoader(
            splits[split_name], batch_size=1, batch_unit='s', on_empty=None
        )
        for batch in loader:
            if batch.edge_src.numel() > 0:
                model.update(batch.edge_src, batch.edge_dst, batch.edge_time)

    # Evaluate test_inductive: warm-up updates memory, scoring only for t >= eval_start
    evaluator = TGRABEvaluator.from_metadata(meta)
    eval_src, eval_dst = evaluator.eval_pairs()
    ind_loader = DGDataLoader(
        splits['test_inductive'], batch_size=1, batch_unit='s', on_empty=None
    )
    scored_snaps = 0
    for timestamp, batch in enumerate(ind_loader, start=ind_start):
        if timestamp >= eval_start:
            y_pred = model(eval_src, eval_dst)
            y_true = build_tgrab_targets(
                eval_src, eval_dst, batch.edge_src, batch.edge_dst, meta.num_nodes
            )
            evaluator.update(y_pred, y_true, timestamp=timestamp)
            scored_snaps += 1
        if batch.edge_src.numel() > 0:
            model.update(batch.edge_src, batch.edge_dst, batch.edge_time)

    assert scored_snaps == 169, f'Expected 169 scored snapshots, got {scored_snaps}'
    tgm_f1 = evaluator.compute()['f1']

    # Independent pure-Python-set online EdgeBank reference over [eval_start, ind_end)
    directed_by_t: Dict[int, Set[Tuple[int, int]]] = {}
    edge_times = data.time[data.edge_mask].numpy()
    edge_index = data.edge_index.numpy()
    for (u, v), t in zip(edge_index, edge_times):
        directed_by_t.setdefault(int(t), set()).add((int(u), int(v)))

    eval_pairs = [(0, v) for v in range(1, meta.num_nodes)] + [
        (v, 0) for v in range(1, meta.num_nodes)
    ]
    seen_edges: Set[Tuple[int, int]] = set()
    ref_f1s: List[float] = []
    for t in range(meta.num_snapshots):
        snap_edges = directed_by_t.get(t, set())
        if t >= eval_start:
            tp = fp = fn = 0
            for pair in eval_pairs:
                pred = pair in seen_edges
                true = pair in snap_edges
                if pred and true:
                    tp += 1
                elif pred and not true:
                    fp += 1
                elif not pred and true:
                    fn += 1
            denom = 2 * tp + fp + fn
            ref_f1s.append((2 * tp) / denom if denom > 0 else 0.0)
        seen_edges.update(snap_edges)

    assert len(ref_f1s) == 169
    ref_f1 = float(sum(ref_f1s) / len(ref_f1s))
    assert abs(tgm_f1 - ref_f1) < 1e-6, (
        f'EdgeBank F1 mismatch: tgm={tgm_f1:.6f} vs ref={ref_f1:.6f}'
    )

    return f'l256 inductive EdgeBank F1={tgm_f1:.6f} == ref={ref_f1:.6f} over 169 snaps'


def verify_configured_num_nodes_without_features() -> str:
    """Verify TGRABMetadata preserves configured N when include_node_features=False."""
    data = DGData.from_tgrab(
        'tgrab-periodicity-det-k2-n1', seed=10, include_node_features=False
    )
    meta = get_tgrab_metadata(data)
    assert data.static_node_x is None
    assert data.num_nodes == 99, (
        f'Expected observed data.num_nodes=99, got {data.num_nodes}'
    )
    assert meta.num_nodes == 100, f'Expected meta.num_nodes=100, got {meta.num_nodes}'
    eval_src, eval_dst = TGRABEvaluator.from_metadata(meta).eval_pairs()
    assert eval_src.numel() == 9900 and eval_dst.numel() == 9900

    return 'data.num_nodes=99, meta.num_nodes=100, evaluator eval_pairs=9900'


def main() -> int:
    checks = [
        ('Table 5 Exact Long-Range', verify_table5_long_range),
        ('Table 3 & App E.2 Periodicity', verify_table3_and_app_e2_periodicity),
        ('Table 4 Cause-and-Effect', verify_table4_cause_effect),
        ('Periodicity Math Invariants', verify_periodicity_invariants),
        ('Cause-Effect Math Invariants', verify_cause_effect_invariants),
        ('Long-Range Math Invariants', verify_long_range_invariants),
        ('TGM E2E (DTDG/CTDG) & Oracle', verify_tgm_e2e_and_oracle),
        ('Scheduled Bounds & Empty Split', verify_scheduled_bounds_and_empty_split),
        (
            'Inductive Warm-up & EdgeBank Ref',
            verify_inductive_warmup_and_edgebank_reference,
        ),
        (
            'Configured N w/o Node Features',
            verify_configured_num_nodes_without_features,
        ),
    ]

    rows: List[Tuple[str, str, float, str]] = []
    t_all = time.perf_counter()
    failed = False

    for label, fn in checks:
        t0 = time.perf_counter()
        try:
            detail = fn()
            status = 'PASS'
        except Exception as exc:
            detail = f'{type(exc).__name__}: {exc}'
            status = 'FAIL'
            failed = True
        rows.append((label, status, time.perf_counter() - t0, detail))

    total_sec = time.perf_counter() - t_all
    col1 = max(len('Check'), max(len(r[0]) for r in rows))
    col4 = max(len('Details'), max(len(r[3]) for r in rows))
    header = f'{"Check":<{col1}} | Status | Time   | {"Details":<{col4}}'
    sep = '-' * len(header)

    print('\nT-GRAB Verification Summary')
    print(sep)
    print(header)
    print(sep)
    for label, status, elapsed, detail in rows:
        print(f'{label:<{col1}} | {status:<6} | {elapsed:5.2f}s | {detail}')
    print(sep)
    passed = sum(1 for r in rows if r[1] == 'PASS')
    print(f'Result: {passed}/{len(rows)} checks passed in {total_sec:.2f}s\n')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
