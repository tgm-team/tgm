from __future__ import annotations

import math
import re
from typing import Any, Tuple

import numpy as np
import torch
from torch import Tensor

from tgm.core import TimeDeltaDG
from tgm.data.dg_data import DGData
from tgm.data.split import MultiTemporalSplit, SplitStrategy, TemporalSplit
from tgm.exceptions import EmptyGraphError

_PERIODICITY_DET_RE = re.compile(
    r'^tgrab-periodicity-det(?:-k(?P<k>\d+)-n(?P<n>\d+))?\Z'
)
_PERIODICITY_STO_RE = re.compile(
    r'^tgrab-periodicity-sto(?:-k(?P<k>\d+)-n(?P<n>\d+))?(?:-p(?P<p_in>\d+(?:\.\d+)?))?\Z'
)
_CAUSE_EFFECT_RE = re.compile(r'^tgrab-cause-effect(?:-l(?P<lag>\d+))?\Z')
_LONG_RANGE_RE = re.compile(
    r'^tgrab-long-range(?:-l(?P<lag>\d+)-d(?P<distance>\d+))?(?:-p(?P<num_paths>\d+))?\Z'
)


def _validate_int(value: int, name: str, minimum: int = 1) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f'{name} must be an integer, got {type(value).__name__}')
    if value < minimum:
        raise ValueError(f'{name} must be >= {minimum}, got {value}')


def _validate_probability(value: float, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f'{name} must be a float in [0, 1], got {type(value).__name__}')
    if math.isnan(value) or not (0.0 <= float(value) <= 1.0):
        raise ValueError(f'{name} must be in [0, 1], got {value}')


def _append_snapshot_edges(
    u: np.ndarray,
    v: np.ndarray,
    timestamp: int,
    undirected: bool,
    edge_index_chunks: list[np.ndarray],
    edge_time_chunks: list[np.ndarray],
) -> None:
    if u.size == 0:
        return
    if undirected:
        src = np.concatenate([u, v])
        dst = np.concatenate([v, u])
    else:
        src = np.minimum(u, v)
        dst = np.maximum(u, v)
    edge_index_chunks.append(np.column_stack((src, dst)).astype(np.int32, copy=False))
    edge_time_chunks.append(np.full(src.shape[0], timestamp, dtype=np.int64))


def _build_tgrab_dg_data(
    edge_index_chunks: list[np.ndarray],
    edge_time_chunks: list[np.ndarray],
    num_nodes: int,
    include_node_features: bool,
    time_delta: TimeDeltaDG | str,
    split_strategy: SplitStrategy,
) -> DGData:
    if not edge_index_chunks:
        raise EmptyGraphError('Generated T-GRAB graph contains no edges')

    edge_index_np = np.concatenate(edge_index_chunks, axis=0)
    edge_time_np = np.concatenate(edge_time_chunks, axis=0)

    edge_index = torch.from_numpy(edge_index_np)
    edge_time = torch.from_numpy(edge_time_np)
    edge_x = torch.ones((edge_index.shape[0], 1), dtype=torch.float32)
    static_node_x = (
        torch.eye(num_nodes, dtype=torch.float32) if include_node_features else None
    )

    data = DGData.from_raw(
        edge_time=edge_time,
        edge_index=edge_index,
        edge_x=edge_x,
        static_node_x=static_node_x,
        time_delta=time_delta,
    )
    data._split_strategy = split_strategy
    return data


def _normalize_tgrab_task(task: str) -> str:
    if not isinstance(task, str):
        raise ValueError(f'Unknown T-GRAB task: {task!r}')
    normalized = task.strip().lower()
    if normalized in {
        'periodicity',
        'periodicity-det',
        'periodicity_det',
        'periodicity-sto',
        'periodicity_sto',
    } or normalized.startswith('tgrab-periodicity'):
        return 'periodicity'
    if normalized in {'cause-effect', 'cause_effect'} or normalized.startswith(
        'tgrab-cause-effect'
    ):
        return 'cause_effect'
    if normalized in {'long-range', 'long_range'} or normalized.startswith(
        'tgrab-long-range'
    ):
        return 'long_range'
    raise ValueError(
        f'Unknown T-GRAB task: {task!r}. Expected one of periodicity, '
        'cause-effect, long-range, or a full tgrab-* dataset name.'
    )


def generate_periodicity_det(
    k: int = 2,
    n: int = 1,
    num_nodes: int = 100,
    p: float = 0.01,
    num_train_periods: int = 40,
    num_val_periods: int = 4,
    num_test_periods: int = 4,
    seed: int = 0,
    undirected: bool = True,
    include_node_features: bool = True,
    time_delta: TimeDeltaDG | str = 's',
) -> DGData:
    r"""Generate a deterministic T-GRAB Periodicity dataset ($\mathcal{P}^{\text{det}}(k, n)$).

    Independently samples `k` static undirected Erdős–Rényi graphs $G^{(1)}, \dots, G^{(k)}
    \sim \text{ER}(N, p)$ and repeats each pattern `n` consecutive snapshots in a cycle
    of length $L = k \cdot n$, i.e., $i_t = (\lfloor t / n \rfloor \bmod k)$.

    Args:
        k (int): Number of distinct graph patterns per period. Defaults to 2.
        n (int): Number of consecutive snapshots each pattern is repeated. Defaults to 1.
        num_nodes (int): Number of nodes $N$ in the graph. Defaults to 100.
        p (float): Erdős–Rényi edge probability in $[0, 1]$. Defaults to 0.01.
        num_train_periods (int): Number of full periods in the train split. Defaults to 40.
        num_val_periods (int): Number of full periods in the validation split. Defaults to 4.
        num_test_periods (int): Number of full periods in the test split. Defaults to 4.
        seed (int): Seed for an isolated `numpy.random.Generator`. Defaults to 0.
        undirected (bool): If True, emit both `(u, v)` and `(v, u)` for every undirected
            edge; otherwise emit canonical `(u, v)` with `u < v`. Defaults to True.
        include_node_features (bool): If True, attach identity `static_node_x` ($I_N$).
            Defaults to True.
        time_delta (TimeDeltaDG | str): Time granularity for snapshot timestamps.
            Defaults to `'s'`.

    Returns:
        DGData: Generated temporal graph dataset with canonical `TemporalSplit`.

    Raises:
        ValueError: If any parameter is out of its valid range.
        EmptyGraphError: If all sampled graphs have zero edges.
    """
    _validate_int(k, 'k', minimum=1)
    _validate_int(n, 'n', minimum=1)
    _validate_int(num_nodes, 'num_nodes', minimum=2)
    _validate_probability(p, 'p')
    _validate_int(num_train_periods, 'num_train_periods', minimum=1)
    _validate_int(num_val_periods, 'num_val_periods', minimum=1)
    _validate_int(num_test_periods, 'num_test_periods', minimum=1)

    rng = np.random.default_rng(seed)
    tri_u, tri_v = np.triu_indices(num_nodes, k=1)
    tri_u = tri_u.astype(np.int32)
    tri_v = tri_v.astype(np.int32)
    num_pairs = tri_u.shape[0]

    patterns: list[Tuple[np.ndarray, np.ndarray]] = []
    for _ in range(k):
        mask = rng.random(num_pairs) < p
        patterns.append((tri_u[mask], tri_v[mask]))

    period_len = k * n
    total_periods = num_train_periods + num_val_periods + num_test_periods
    total_steps = total_periods * period_len

    edge_index_chunks: list[np.ndarray] = []
    edge_time_chunks: list[np.ndarray] = []
    for t in range(total_steps):
        pattern_idx = (t // n) % k
        u, v = patterns[pattern_idx]
        _append_snapshot_edges(u, v, t, undirected, edge_index_chunks, edge_time_chunks)

    val_time = num_train_periods * period_len
    test_time = (num_train_periods + num_val_periods) * period_len
    split_strategy = TemporalSplit(val_time=val_time, test_time=test_time)

    return _build_tgrab_dg_data(
        edge_index_chunks=edge_index_chunks,
        edge_time_chunks=edge_time_chunks,
        num_nodes=num_nodes,
        include_node_features=include_node_features,
        time_delta=time_delta,
        split_strategy=split_strategy,
    )


def generate_periodicity_sto(
    k: int = 2,
    n: int = 1,
    num_nodes: int = 100,
    num_communities: int = 3,
    p_in: float = 0.9,
    p_out: float = 0.01,
    num_train_periods: int = 40,
    num_val_periods: int = 4,
    num_test_periods: int = 4,
    seed: int = 0,
    undirected: bool = True,
    include_node_features: bool = True,
    time_delta: TimeDeltaDG | str = 's',
) -> DGData:
    r"""Generate a stochastic T-GRAB Periodicity dataset ($\mathcal{P}^{\text{sto}}(k, n)$).

    Constructs `k` stochastic block model (SBM) distributions with balanced community
    sizes and independently permuted node-to-community assignments. At each snapshot `t`,
    a fresh undirected graph is drawn from distribution $D_{i_t}$ where
    $i_t = (\lfloor t / n \rfloor \bmod k)$.

    Args:
        k (int): Number of distinct SBM distributions per period. Defaults to 2.
        n (int): Number of consecutive snapshots each distribution is repeated. Defaults to 1.
        num_nodes (int): Number of nodes $N$ in the graph. Defaults to 100.
        num_communities (int): Number of balanced SBM communities. Defaults to 3.
        p_in (float): Intra-community edge probability in $[0, 1]$. Defaults to 0.9.
        p_out (float): Inter-community edge probability in $[0, 1]$. Defaults to 0.01.
        num_train_periods (int): Number of full periods in the train split. Defaults to 40.
        num_val_periods (int): Number of full periods in the validation split. Defaults to 4.
        num_test_periods (int): Number of full periods in the test split. Defaults to 4.
        seed (int): Seed for an isolated `numpy.random.Generator`. Defaults to 0.
        undirected (bool): If True, emit both `(u, v)` and `(v, u)` for every undirected
            edge; otherwise emit canonical `(u, v)` with `u < v`. Defaults to True.
        include_node_features (bool): If True, attach identity `static_node_x` ($I_N$).
            Defaults to True.
        time_delta (TimeDeltaDG | str): Time granularity for snapshot timestamps.
            Defaults to `'s'`.

    Returns:
        DGData: Generated temporal graph dataset with canonical `TemporalSplit`.

    Raises:
        ValueError: If any parameter is out of its valid range.
        EmptyGraphError: If all sampled graphs have zero edges.
    """
    _validate_int(k, 'k', minimum=1)
    _validate_int(n, 'n', minimum=1)
    _validate_int(num_nodes, 'num_nodes', minimum=2)
    _validate_int(num_communities, 'num_communities', minimum=1)
    if num_communities > num_nodes:
        raise ValueError(
            f'num_communities ({num_communities}) must be <= num_nodes ({num_nodes})'
        )
    _validate_probability(p_in, 'p_in')
    _validate_probability(p_out, 'p_out')
    _validate_int(num_train_periods, 'num_train_periods', minimum=1)
    _validate_int(num_val_periods, 'num_val_periods', minimum=1)
    _validate_int(num_test_periods, 'num_test_periods', minimum=1)

    rng = np.random.default_rng(seed)
    tri_u, tri_v = np.triu_indices(num_nodes, k=1)
    tri_u = tri_u.astype(np.int32)
    tri_v = tri_v.astype(np.int32)
    num_pairs = tri_u.shape[0]

    base_size, remainder = divmod(num_nodes, num_communities)
    block_sizes = [
        base_size + (1 if i < remainder else 0) for i in range(num_communities)
    ]
    base_communities = np.repeat(
        np.arange(num_communities, dtype=np.int32), block_sizes
    )

    pattern_probs: list[np.ndarray] = []
    for _ in range(k):
        comms = rng.permutation(base_communities)
        same_comm = comms[tri_u] == comms[tri_v]
        pattern_probs.append(np.where(same_comm, p_in, p_out))

    period_len = k * n
    total_periods = num_train_periods + num_val_periods + num_test_periods
    total_steps = total_periods * period_len

    edge_index_chunks: list[np.ndarray] = []
    edge_time_chunks: list[np.ndarray] = []
    for t in range(total_steps):
        pattern_idx = (t // n) % k
        mask = rng.random(num_pairs) < pattern_probs[pattern_idx]
        _append_snapshot_edges(
            tri_u[mask], tri_v[mask], t, undirected, edge_index_chunks, edge_time_chunks
        )

    val_time = num_train_periods * period_len
    test_time = (num_train_periods + num_val_periods) * period_len
    split_strategy = TemporalSplit(val_time=val_time, test_time=test_time)

    return _build_tgrab_dg_data(
        edge_index_chunks=edge_index_chunks,
        edge_time_chunks=edge_time_chunks,
        num_nodes=num_nodes,
        include_node_features=include_node_features,
        time_delta=time_delta,
        split_strategy=split_strategy,
    )


def generate_cause_effect(
    lag: int = 1,
    num_nodes: int = 101,
    p: float = 0.01,
    num_effect_steps: int = 4000,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    test_inductive_ratio: float = 0.0,
    test_inductive_node_ratio: float = 0.0,
    p_inductive: float = 0.02,
    seed: int = 0,
    undirected: bool = True,
    include_node_features: bool = True,
    time_delta: TimeDeltaDG | str = 's',
) -> DGData:
    r"""Generate a T-GRAB Delayed Cause-and-Effect dataset ($\mathcal{C}\mathcal{E}(\ell)$).

    Node `0` is the memory node $v_{\mathcal{M}}$ and nodes `1 .. num_nodes - 1` form
    the base node set. At each snapshot `t`, cause edges $E_t^{(c)}$ are drawn from an
    Erdős–Rényi graph on the active base node pool, and for $t \ge \ell$ every node that
    was incident to a cause edge at step $t - \ell$ connects to node `0`.

    When `test_inductive_ratio > 0`, base nodes are partitioned into disjoint
    transductive and inductive pools, an additional chronological inductive test split is
    appended via `MultiTemporalSplit`, and the causal active-node buffer is reset at the
    inductive boundary so transductive nodes never leak into inductive effect edges.

    Args:
        lag (int): Temporal lag $\ell$ between cause and effect snapshots. Defaults to 1.
        num_nodes (int): Total number of nodes $N$ including node `0`. Defaults to 101.
        p (float): Erdős–Rényi edge probability on transductive base nodes. Defaults to 0.01.
        num_effect_steps (int): Number of post-warmup snapshots ($T = \text{num\_effect\_steps} + \ell$).
            Defaults to 4000.
        val_ratio (float): Fraction of total snapshots assigned to validation. Defaults to 0.1.
        test_ratio (float): Fraction of total snapshots assigned to transductive test.
            Defaults to 0.1.
        test_inductive_ratio (float): Optional fraction of total snapshots assigned to an
            inductive test split. Defaults to 0.0.
        test_inductive_node_ratio (float): Fraction of base nodes reserved for the inductive
            test split when `test_inductive_ratio > 0`. Defaults to 0.0.
        p_inductive (float): Erdős–Rényi edge probability on inductive base nodes.
            Defaults to 0.02.
        seed (int): Seed for an isolated `numpy.random.Generator`. Defaults to 0.
        undirected (bool): If True, emit both `(u, v)` and `(v, u)` for every undirected
            edge; otherwise emit canonical `(u, v)` with `u < v`. Defaults to True.
        include_node_features (bool): If True, attach identity `static_node_x` ($I_N$).
            Defaults to True.
        time_delta (TimeDeltaDG | str): Time granularity for snapshot timestamps.
            Defaults to `'s'`.

    Returns:
        DGData: Generated dataset with `TemporalSplit` (3-way) or `MultiTemporalSplit`
            (4-way when `test_inductive_ratio > 0`).

    Raises:
        ValueError: If any parameter or split configuration is invalid.
        EmptyGraphError: If the generated graph has zero edges.
    """
    _validate_int(lag, 'lag', minimum=1)
    _validate_int(num_nodes, 'num_nodes', minimum=3)
    _validate_probability(p, 'p')
    _validate_probability(p_inductive, 'p_inductive')
    _validate_int(num_effect_steps, 'num_effect_steps', minimum=1)
    _validate_probability(val_ratio, 'val_ratio')
    _validate_probability(test_ratio, 'test_ratio')
    _validate_probability(test_inductive_ratio, 'test_inductive_ratio')
    _validate_probability(test_inductive_node_ratio, 'test_inductive_node_ratio')

    if val_ratio <= 0.0 or test_ratio <= 0.0:
        raise ValueError(
            f'val_ratio ({val_ratio}) and test_ratio ({test_ratio}) must be > 0'
        )
    if val_ratio + test_ratio + test_inductive_ratio >= 1.0:
        raise ValueError(
            'val_ratio + test_ratio + test_inductive_ratio must be < 1.0, '
            f'got {val_ratio + test_ratio + test_inductive_ratio}'
        )

    total_steps = num_effect_steps + lag
    val_steps = int(val_ratio * total_steps)
    test_steps = int(test_ratio * total_steps)
    has_inductive = test_inductive_ratio > 0.0
    test_inductive_steps = (
        int(test_inductive_ratio * total_steps) if has_inductive else 0
    )
    train_steps = total_steps - val_steps - test_steps - test_inductive_steps

    if train_steps <= 0 or val_steps <= 0 or test_steps <= 0:
        raise ValueError(
            f'All splits must be non-empty; got train={train_steps}, '
            f'val={val_steps}, test={test_steps}'
        )
    if train_steps <= lag:
        raise ValueError(
            f'train_steps ({train_steps}) must be > lag ({lag}) so warm-up steps '
            'stay inside the train split'
        )

    num_base_nodes = num_nodes - 1
    if has_inductive:
        if not (0.0 < test_inductive_node_ratio < 1.0):
            raise ValueError(
                'test_inductive_node_ratio must be in (0, 1) when '
                f'test_inductive_ratio > 0, got {test_inductive_node_ratio}'
            )
        if test_inductive_steps <= lag:
            raise ValueError(
                f'test_inductive_steps ({test_inductive_steps}) must be > lag ({lag})'
            )
        num_inductive_nodes = int(test_inductive_node_ratio * num_base_nodes)
        num_transductive_nodes = num_base_nodes - num_inductive_nodes
        if num_transductive_nodes < 2 or num_inductive_nodes < 2:
            raise ValueError(
                'Inductive cause-and-effect requires at least 2 transductive and '
                f'2 inductive base nodes, got {num_transductive_nodes} transductive '
                f'and {num_inductive_nodes} inductive'
            )
    else:
        num_transductive_nodes = num_base_nodes
        num_inductive_nodes = 0

    val_start = train_steps
    test_start = train_steps + val_steps
    test_inductive_start = train_steps + val_steps + test_steps

    rng = np.random.default_rng(seed)

    trans_u, trans_v = np.triu_indices(num_transductive_nodes, k=1)
    trans_u = trans_u.astype(np.int32) + 1
    trans_v = trans_v.astype(np.int32) + 1
    num_trans_pairs = trans_u.shape[0]

    ind_u = np.empty(0, dtype=np.int32)
    ind_v = np.empty(0, dtype=np.int32)
    num_ind_pairs = 0
    if has_inductive:
        ind_offset = 1 + num_transductive_nodes
        raw_ind_u, raw_ind_v = np.triu_indices(num_inductive_nodes, k=1)
        ind_u = raw_ind_u.astype(np.int32) + ind_offset
        ind_v = raw_ind_v.astype(np.int32) + ind_offset
        num_ind_pairs = ind_u.shape[0]

    active_history: list[np.ndarray] = []
    edge_index_chunks: list[np.ndarray] = []
    edge_time_chunks: list[np.ndarray] = []

    for t in range(total_steps):
        if t < test_inductive_start:
            mask = rng.random(num_trans_pairs) < p
            cause_u = trans_u[mask]
            cause_v = trans_v[mask]
            delayed_active = (
                active_history[t - lag] if t >= lag else np.empty(0, dtype=np.int32)
            )
        else:
            mask = rng.random(num_ind_pairs) < p_inductive
            cause_u = ind_u[mask]
            cause_v = ind_v[mask]
            # Reset causal buffer at test_inductive_start to avoid transductive leakage
            delayed_active = (
                active_history[t - lag]
                if (t - test_inductive_start) >= lag
                else np.empty(0, dtype=np.int32)
            )

        if cause_u.size > 0:
            active_t = np.unique(np.concatenate([cause_u, cause_v]))
        else:
            active_t = np.empty(0, dtype=np.int32)
        active_history.append(active_t)

        if delayed_active.size > 0:
            effect_u = np.zeros(delayed_active.shape[0], dtype=np.int32)
            effect_v = delayed_active
            u = np.concatenate([cause_u, effect_u]) if cause_u.size > 0 else effect_u
            v = np.concatenate([cause_v, effect_v]) if cause_v.size > 0 else effect_v
        else:
            u = cause_u
            v = cause_v

        _append_snapshot_edges(u, v, t, undirected, edge_index_chunks, edge_time_chunks)

    split_strategy: SplitStrategy
    if has_inductive:
        split_strategy = MultiTemporalSplit(
            (val_start, test_start, test_inductive_start)
        )
    else:
        split_strategy = TemporalSplit(val_time=val_start, test_time=test_start)

    return _build_tgrab_dg_data(
        edge_index_chunks=edge_index_chunks,
        edge_time_chunks=edge_time_chunks,
        num_nodes=num_nodes,
        include_node_features=include_node_features,
        time_delta=time_delta,
        split_strategy=split_strategy,
    )


def generate_long_range(
    lag: int = 1,
    distance: int = 1,
    num_paths: int = 3,
    num_nodes: int = 102,
    num_effect_steps: int = 4000,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 0,
    undirected: bool = True,
    include_node_features: bool = True,
    time_delta: TimeDeltaDG | str = 's',
) -> DGData:
    r"""Generate a T-GRAB Spatio-Temporal Long-Range dataset ($\mathcal{L}\mathcal{R}_P(\ell, d)$).

    Node `0` is the target node $v_{\mathcal{T}}$, node `1` is the source node
    $v_{\mathcal{S}}$, and nodes `2 .. num_nodes - 1` form the intermediate node pool.
    At every snapshot `t` (including `t = 0`), `num_paths * distance` distinct
    intermediate nodes are sampled uniformly without replacement to form `num_paths`
    node-disjoint paths of length `distance` starting at node `1`. For $t \ge \ell$,
    node `0` connects to the `num_paths` path endpoints from snapshot $t - \ell$.

    Args:
        lag (int): Temporal lag $\ell$ between cause paths and target edges. Defaults to 1.
        distance (int): Spatial path length $d$ from source node `1` to each endpoint.
            Defaults to 1.
        num_paths (int): Number of disjoint paths $P$ per snapshot. Defaults to 3.
        num_nodes (int): Total number of nodes $N \ge 2 + P \cdot d$. Defaults to 102.
        num_effect_steps (int): Number of post-warmup snapshots ($T = \text{num\_effect\_steps} + \ell$).
            Defaults to 4000.
        val_ratio (float): Fraction of total snapshots assigned to validation. Defaults to 0.1.
        test_ratio (float): Fraction of total snapshots assigned to test. Defaults to 0.1.
        seed (int): Seed for an isolated `numpy.random.Generator`. Defaults to 0.
        undirected (bool): If True, emit both `(u, v)` and `(v, u)` for every undirected
            edge; otherwise emit canonical `(u, v)` with `u < v`. Defaults to True.
        include_node_features (bool): If True, attach identity `static_node_x` ($I_N$).
            Defaults to True.
        time_delta (TimeDeltaDG | str): Time granularity for snapshot timestamps.
            Defaults to `'s'`.

    Returns:
        DGData: Generated dataset with canonical `TemporalSplit`.

    Raises:
        ValueError: If any parameter or split configuration is invalid.
    """
    _validate_int(lag, 'lag', minimum=1)
    _validate_int(distance, 'distance', minimum=1)
    _validate_int(num_paths, 'num_paths', minimum=1)
    _validate_int(num_effect_steps, 'num_effect_steps', minimum=1)
    min_nodes = 2 + num_paths * distance
    _validate_int(num_nodes, 'num_nodes', minimum=min_nodes)
    _validate_probability(val_ratio, 'val_ratio')
    _validate_probability(test_ratio, 'test_ratio')

    if val_ratio <= 0.0 or test_ratio <= 0.0:
        raise ValueError(
            f'val_ratio ({val_ratio}) and test_ratio ({test_ratio}) must be > 0'
        )
    if val_ratio + test_ratio >= 1.0:
        raise ValueError(
            f'val_ratio + test_ratio must be < 1.0, got {val_ratio + test_ratio}'
        )

    total_steps = num_effect_steps + lag
    val_steps = int(val_ratio * total_steps)
    test_steps = int(test_ratio * total_steps)
    train_steps = total_steps - val_steps - test_steps
    if train_steps <= 0 or val_steps <= 0 or test_steps <= 0:
        raise ValueError(
            f'All splits must be non-empty; got train={train_steps}, '
            f'val={val_steps}, test={test_steps}'
        )
    if train_steps <= lag:
        raise ValueError(
            f'train_steps ({train_steps}) must be > lag ({lag}) so warm-up steps '
            'stay inside the train split'
        )

    rng = np.random.default_rng(seed)
    pool_size = num_nodes - 2
    sample_size = num_paths * distance
    source_nodes = np.ones(num_paths, dtype=np.int32)
    target_nodes = np.zeros(num_paths, dtype=np.int32)

    endpoints_history = np.empty((total_steps, num_paths), dtype=np.int32)
    edge_index_chunks: list[np.ndarray] = []
    edge_time_chunks: list[np.ndarray] = []

    for t in range(total_steps):
        paths = (
            rng.choice(pool_size, size=sample_size, replace=False)
            .astype(np.int32)
            .reshape(num_paths, distance)
            + 2
        )
        endpoints_history[t] = paths[:, -1]

        if distance == 1:
            cause_u = source_nodes
            cause_v = paths[:, 0]
        else:
            cause_u = np.concatenate([source_nodes, paths[:, :-1].ravel()])
            cause_v = np.concatenate([paths[:, 0], paths[:, 1:].ravel()])

        if t >= lag:
            u = np.concatenate([cause_u, target_nodes])
            v = np.concatenate([cause_v, endpoints_history[t - lag]])
        else:
            u = cause_u
            v = cause_v

        _append_snapshot_edges(u, v, t, undirected, edge_index_chunks, edge_time_chunks)

    split_strategy = TemporalSplit(
        val_time=train_steps, test_time=train_steps + val_steps
    )
    return _build_tgrab_dg_data(
        edge_index_chunks=edge_index_chunks,
        edge_time_chunks=edge_time_chunks,
        num_nodes=num_nodes,
        include_node_features=include_node_features,
        time_delta=time_delta,
        split_strategy=split_strategy,
    )


def load_tgrab(name: str, **kwargs: Any) -> DGData:
    """Dispatch a canonical T-GRAB benchmark name to its generator.

    Supported naming patterns:
        - `'tgrab-periodicity-det'` or `'tgrab-periodicity-det-k{k}-n{n}'`
        - `'tgrab-periodicity-sto'` or `'tgrab-periodicity-sto-k{k}-n{n}'`
          (optional `-p{p_in}`, e.g. `-p0.5` or `-p0.9`)
        - `'tgrab-cause-effect'` or `'tgrab-cause-effect-l{lag}'`
        - `'tgrab-long-range'` or `'tgrab-long-range-l{lag}-d{distance}'`
          (optional `-p{num_paths}`)

    Any explicit keyword arguments override parameters parsed from `name`.

    Args:
        name (str): Canonical T-GRAB dataset identifier.
        **kwargs (Any): Optional generator keyword overrides.

    Returns:
        DGData: Generated T-GRAB temporal graph dataset.

    Raises:
        ValueError: If `name` does not match any supported T-GRAB pattern.
    """
    if not isinstance(name, str):
        raise ValueError(
            f'T-GRAB dataset name must be a str, got {type(name).__name__}'
        )

    params: dict[str, Any] = {}

    match = _PERIODICITY_DET_RE.match(name)
    if match is not None:
        if match.group('k') is not None:
            params['k'] = int(match.group('k'))
            params['n'] = int(match.group('n'))
        params.update(kwargs)
        return generate_periodicity_det(**params)

    match = _PERIODICITY_STO_RE.match(name)
    if match is not None:
        if match.group('k') is not None:
            params['k'] = int(match.group('k'))
            params['n'] = int(match.group('n'))
        if match.group('p_in') is not None:
            params['p_in'] = float(match.group('p_in'))
        params.update(kwargs)
        return generate_periodicity_sto(**params)

    match = _CAUSE_EFFECT_RE.match(name)
    if match is not None:
        if match.group('lag') is not None:
            params['lag'] = int(match.group('lag'))
        params.update(kwargs)
        return generate_cause_effect(**params)

    match = _LONG_RANGE_RE.match(name)
    if match is not None:
        if match.group('lag') is not None:
            params['lag'] = int(match.group('lag'))
            params['distance'] = int(match.group('distance'))
        if match.group('num_paths') is not None:
            params['num_paths'] = int(match.group('num_paths'))
        params.update(kwargs)
        return generate_long_range(**params)

    raise ValueError(
        f'Unknown T-GRAB dataset name: {name!r}. Supported patterns: '
        "'tgrab-periodicity-det[-k{k}-n{n}]', "
        "'tgrab-periodicity-sto[-k{k}-n{n}][-p{p_in}]', "
        "'tgrab-cause-effect[-l{lag}]', "
        "'tgrab-long-range[-l{lag}-d{distance}][-p{num_paths}]'."
    )


def get_tgrab_eval_pairs(
    task: str,
    num_nodes: int,
    device: torch.device | str | None = None,
    undirected: bool = True,
) -> Tuple[Tensor, Tensor]:
    r"""Return the canonical evaluation node pairs for a T-GRAB task.

    When `undirected=True` (matching T-GRAB's bidirectional edge streams):
    - Periodicity tasks evaluate all $N(N - 1)$ off-diagonal directed pairs `(u, v)`.
    - Cause-and-Effect and Long-Range tasks evaluate all $2(N - 1)$ off-diagonal pairs
      incident to node `0`: `(0, v)` and `(v, 0)` for $v \in \{1, \dots, N - 1\}$.

    When `undirected=False` (matching canonical `u < v` edge streams):
    - Periodicity tasks evaluate all $N(N - 1) / 2$ upper-triangular pairs `(u, v)`.
    - Cause-and-Effect and Long-Range tasks evaluate all $N - 1$ pairs `(0, v)`.

    Args:
        task (str): Short task name (`'periodicity'`, `'cause-effect'`, `'long-range'`)
            or full `'tgrab-*'` dataset name.
        num_nodes (int): Total number of nodes $N$ in the graph.
        device (torch.device | str | None): Optional target device for returned tensors.
        undirected (bool): Whether to return bidirectional `(u, v)` and `(v, u)` pairs
            (`True`) or canonical `u < v` pairs (`False`). Defaults to True.

    Returns:
        Tuple[Tensor, Tensor]: `(eval_src, eval_dst)` 1D `torch.int32` tensors.

    Raises:
        ValueError: If `task` is unknown or `num_nodes < 2`.
    """
    family = _normalize_tgrab_task(task)
    _validate_int(num_nodes, 'num_nodes', minimum=2)

    if family == 'periodicity':
        if not undirected:
            tri = torch.triu_indices(num_nodes, num_nodes, offset=1, device=device)
            return tri[0].to(torch.int32), tri[1].to(torch.int32)
        nodes = torch.arange(num_nodes, dtype=torch.int32, device=device)
        src = nodes.repeat_interleave(num_nodes - 1)
        grid = nodes.unsqueeze(0).expand(num_nodes, num_nodes)
        off_diag = ~torch.eye(num_nodes, dtype=torch.bool, device=device)
        dst = grid[off_diag]
        return src, dst

    others = torch.arange(1, num_nodes, dtype=torch.int32, device=device)
    zeros = torch.zeros(num_nodes - 1, dtype=torch.int32, device=device)
    if not undirected:
        return zeros, others
    src = torch.cat([zeros, others])
    dst = torch.cat([others, zeros])
    return src, dst


def build_tgrab_targets(
    eval_src: Tensor,
    eval_dst: Tensor,
    pos_src: Tensor,
    pos_dst: Tensor,
    num_nodes: int,
) -> Tensor:
    """Build binary ground-truth labels for candidate evaluation pairs in a snapshot.

    Uses exact 64-bit integer pair keys (`src * num_nodes + dst`) with `torch.isin`
    for vectorized membership testing.

    Args:
        eval_src (Tensor): 1D candidate source node IDs of shape `(M,)`.
        eval_dst (Tensor): 1D candidate destination node IDs of shape `(M,)`.
        pos_src (Tensor): 1D positive edge source node IDs of shape `(E,)`.
        pos_dst (Tensor): 1D positive edge destination node IDs of shape `(E,)`.
        num_nodes (int): Total number of nodes $N$ used as radix stride.

    Returns:
        Tensor: 1D `torch.float32` tensor of shape `(M,)` with values in `{0.0, 1.0}`
            on `eval_src.device`.

    Raises:
        ValueError: If input shapes are mismatched or `num_nodes < 1`.
    """
    _validate_int(num_nodes, 'num_nodes', minimum=1)
    if eval_src.ndim != 1 or eval_dst.ndim != 1 or eval_src.shape != eval_dst.shape:
        raise ValueError(
            f'eval_src and eval_dst must be 1D tensors with identical shape, '
            f'got {tuple(eval_src.shape)} and {tuple(eval_dst.shape)}'
        )
    if pos_src.ndim != 1 or pos_dst.ndim != 1 or pos_src.shape != pos_dst.shape:
        raise ValueError(
            f'pos_src and pos_dst must be 1D tensors with identical shape, '
            f'got {tuple(pos_src.shape)} and {tuple(pos_dst.shape)}'
        )
    if pos_src.numel() == 0:
        return torch.zeros(eval_src.shape, dtype=torch.float32, device=eval_src.device)

    eval_keys = eval_src.to(torch.int64) * num_nodes + eval_dst.to(
        device=eval_src.device, dtype=torch.int64
    )
    pos_keys = pos_src.to(
        device=eval_src.device, dtype=torch.int64
    ) * num_nodes + pos_dst.to(device=eval_src.device, dtype=torch.int64)
    return torch.isin(eval_keys, pos_keys).to(torch.float32)


def compute_tgrab_snapshot_metrics(
    y_pred_probs: Tensor,
    y_true: Tensor,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute binary link-prediction metrics for a single T-GRAB snapshot.

    Uses `zero_division=0.0` semantics for precision, recall, and F1.

    Args:
        y_pred_probs (Tensor): Predicted link probabilities.
        y_true (Tensor): Binary ground-truth targets (`0`/`1` or boolean) with matching shape.
        threshold (float): Classification threshold in $[0, 1]$. Defaults to 0.5.

    Returns:
        dict[str, float]: Dictionary with keys `'f1'`, `'precision'`, `'recall'`,
            and `'accuracy'`.

    Raises:
        ValueError: If tensors are empty, have mismatched shapes, or `threshold` is invalid.
    """
    _validate_probability(threshold, 'threshold')
    if y_pred_probs.shape != y_true.shape:
        raise ValueError(
            f'y_pred_probs and y_true must have identical shape, '
            f'got {tuple(y_pred_probs.shape)} and {tuple(y_true.shape)}'
        )
    if y_true.numel() == 0:
        raise ValueError('y_pred_probs and y_true must be non-empty')

    pred_pos = y_pred_probs.reshape(-1) >= threshold
    true_pos = y_true.reshape(-1).to(device=pred_pos.device) >= 0.5

    tp = int((pred_pos & true_pos).sum().item())
    fp = int((pred_pos & ~true_pos).sum().item())
    fn = int((~pred_pos & true_pos).sum().item())
    tn = int((~pred_pos & ~true_pos).sum().item())

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    return {
        'f1': float(f1),
        'precision': float(precision),
        'recall': float(recall),
        'accuracy': float(accuracy),
    }


class TGRABEvaluator:
    """Snapshot-averaged evaluator implementing the T-GRAB evaluation protocol.

    Accumulates per-snapshot binary classification metrics (`f1`, `precision`,
    `recall`, `accuracy`) and optionally tracks Periodicity change-point F1 when
    `period_repeat` (`n`) and snapshot timestamps are provided.

    Args:
        task (str): Short task name or full `'tgrab-*'` dataset name.
        num_nodes (int): Total number of nodes $N$ in the graph.
        threshold (float): Probability threshold in $[0, 1]$. Defaults to 0.5.
        period_repeat (int | None): Pattern repetition count $n$ for Periodicity
            change-point tracking. A snapshot is counted as a change point when
            `timestamp > 0 and timestamp % period_repeat == 0`. Defaults to None.
        undirected (bool): Whether `eval_pairs()` returns bidirectional `(u, v)` and
            `(v, u)` pairs (`True`) or canonical `u < v` pairs (`False`). Defaults to True.

    Raises:
        ValueError: If `task`, `num_nodes`, `threshold`, or `period_repeat` is invalid.
    """

    def __init__(
        self,
        task: str,
        num_nodes: int,
        threshold: float = 0.5,
        period_repeat: int | None = None,
        undirected: bool = True,
    ) -> None:
        self.task = _normalize_tgrab_task(task)
        _validate_int(num_nodes, 'num_nodes', minimum=2)
        _validate_probability(threshold, 'threshold')
        if period_repeat is not None:
            _validate_int(period_repeat, 'period_repeat', minimum=1)

        self.num_nodes = num_nodes
        self.threshold = float(threshold)
        self.period_repeat = period_repeat
        self.undirected = undirected
        self._f1s: list[float] = []
        self._precisions: list[float] = []
        self._recalls: list[float] = []
        self._accuracies: list[float] = []
        self._change_point_f1s: list[float] = []

    def eval_pairs(
        self, device: torch.device | str | None = None
    ) -> Tuple[Tensor, Tensor]:
        """Return canonical candidate `(src, dst)` pairs for this evaluator's task."""
        return get_tgrab_eval_pairs(
            self.task, self.num_nodes, device=device, undirected=self.undirected
        )

    def update(
        self,
        y_pred_probs: Tensor,
        y_true: Tensor,
        timestamp: int | None = None,
    ) -> dict[str, float]:
        """Record metrics for one evaluated snapshot.

        Args:
            y_pred_probs (Tensor): Predicted probabilities for the snapshot's eval pairs.
            y_true (Tensor): Binary ground-truth targets for the snapshot's eval pairs.
            timestamp (int | None): Optional 0-indexed snapshot timestamp used to detect
                Periodicity change points (`timestamp > 0 and timestamp % period_repeat == 0`).

        Returns:
            dict[str, float]: Metrics computed for this single snapshot.
        """
        metrics = compute_tgrab_snapshot_metrics(
            y_pred_probs, y_true, threshold=self.threshold
        )
        self._f1s.append(metrics['f1'])
        self._precisions.append(metrics['precision'])
        self._recalls.append(metrics['recall'])
        self._accuracies.append(metrics['accuracy'])

        if (
            self.period_repeat is not None
            and timestamp is not None
            and timestamp > 0
            and timestamp % self.period_repeat == 0
        ):
            self._change_point_f1s.append(metrics['f1'])

        return metrics

    def compute(self) -> dict[str, float]:
        """Compute snapshot-averaged metrics across all recorded snapshots.

        Returns:
            dict[str, float]: Snapshot-averaged `'f1'`, `'precision'`, `'recall'`,
                `'accuracy'`, plus `'change_point_f1'` when `period_repeat` is set and
                at least one change-point snapshot was recorded.
        """
        if not self._f1s:
            return {
                'f1': 0.0,
                'precision': 0.0,
                'recall': 0.0,
                'accuracy': 0.0,
            }

        results = {
            'f1': float(np.mean(self._f1s)),
            'precision': float(np.mean(self._precisions)),
            'recall': float(np.mean(self._recalls)),
            'accuracy': float(np.mean(self._accuracies)),
        }
        if self.period_repeat is not None and self._change_point_f1s:
            results['change_point_f1'] = float(np.mean(self._change_point_f1s))
        return results

    def reset(self) -> None:
        """Clear all accumulated per-snapshot metrics."""
        self._f1s.clear()
        self._precisions.clear()
        self._recalls.clear()
        self._accuracies.clear()
        self._change_point_f1s.clear()
