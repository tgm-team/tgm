# T-GRAB Benchmark Tutorial

[`T-GRAB`](https://arxiv.org/abs/2507.10183) (Temporal Graph Reasoning Benchmark, KDD '26) is natively supported in `TGM` with pure NumPy/PyTorch synthetic generators—no extra downloads or third-party dependencies required.

This tutorial introduces the four T-GRAB task families, shows how to generate datasets via `DGData.from_tgrab`, slice scheduled splits with `get_tgrab_metadata` and `slice_tgrab_splits`, load them in discrete-time (DTDG) and continuous-time (CTDG) modes, evaluate predictions with `TGRABEvaluator.from_metadata`, and run the pre-packaged baseline and verification scripts.

## T-GRAB Task Families

T-GRAB isolates fundamental temporal and spatio-temporal reasoning capabilities in dynamic link prediction across four synthetic task families:

| Task Family | Dataset Pattern | Default $N$ | Snapshots $T$ | Default Split | Evaluation Pairs |
| --- | --- | :---: | :---: | --- | --- |
| **Deterministic Periodicity** ($\mathcal{P}^{\text{det}}(k, n)$) | `tgrab-periodicity-det[-k{k}-n{n}]` | 100 | $48kn$ | 40 / 4 / 4 periods (`TGRABSplit`) | All $N(N-1)$ off-diagonal pairs |
| **Stochastic Periodicity** ($\mathcal{P}^{\text{sto}}(k, n)$) | `tgrab-periodicity-sto[-k{k}-n{n}][-p{p_in}]` | 100 | $48kn$ | 40 / 4 / 4 periods (`TGRABSplit`) | All $N(N-1)$ off-diagonal pairs |
| **Delayed Cause-and-Effect** ($\mathcal{C}\mathcal{E}(\ell)$) | `tgrab-cause-effect[-l{lag}]` | 101 | $4000 + \ell$ | 80 / 10 / 10 or 70 / 10 / 10 / 10 (`TGRABSplit`) | $2(N-1)$ pairs incident to node `0` |
| **Long-Range Spatio-Temporal** ($\mathcal{L}\mathcal{R}_P(\ell, d)$) | `tgrab-long-range[-l{lag}-d{distance}][-p{num_paths}]` | 102 | $4000 + \ell$ | 80 / 10 / 10 (`TGRABSplit`) | $2(N-1)$ pairs incident to node `0` |

1. **Deterministic Periodicity**: Independently samples $k$ Erdős–Rényi graphs $G^{(1)}, \dots, G^{(k)} \sim \text{ER}(N, p)$ and cycles through them with each pattern repeated $n$ consecutive snapshots ($i_t = \lfloor t / n \rfloor \bmod k$). Tests counting ($k=2$, varying $n$) and pattern memorization ($n=1$, varying $k$).
2. **Stochastic Periodicity**: Cycles through $k$ balanced 3-community Stochastic Block Model (SBM) distributions ($p_{\text{in}} \in \{0.5, 0.9\}$, $p_{\text{out}} = 0.01$), sampling a fresh graph at every snapshot $t$. Tests tracking periodic distributional shifts rather than memorizing exact edges.
3. **Delayed Cause-and-Effect**: At each snapshot $t$, base nodes $\{1, \dots, N-1\}$ form a random cause graph $G_t^{(c)} \sim \text{ER}(N-1, p)$. For $t \ge \ell$, every node active in $G_{t-\ell}^{(c)}$ connects to the memory node `0`. Passing `test_inductive_ratio > 0` partitions base nodes into disjoint transductive and inductive pools and appends a 4th `'test_inductive'` split with a clean causal buffer reset (zero transductive leakage).
4. **Long-Range Spatio-Temporal**: At every snapshot $t$ (including $t = 0$), $P$ vertex-disjoint paths of length $d$ are sampled uniformly without replacement from intermediate nodes $\{2, \dots, N-1\}$ starting at source node `1`. For $t \ge \ell$, target node `0` connects to the $P$ path endpoints from snapshot $t - \ell$.

## Loading T-GRAB Datasets & Metadata

Generate any T-GRAB benchmark dataset directly with `DGData.from_tgrab`, then inspect its attached `TGRABMetadata` via `get_tgrab_metadata` and construct bounded per-split `DGraph` views via `slice_tgrab_splits`:

```python
from tgm.data import DGData
from tgm.data.tgrab import get_tgrab_metadata, slice_tgrab_splits

# 1. Deterministic periodicity: k=2 patterns repeated n=4 snapshots each
det_data = DGData.from_tgrab('tgrab-periodicity-det-k2-n4', seed=0)
det_meta = get_tgrab_metadata(det_data)
det_splits = slice_tgrab_splits(det_data)  # {'train', 'val', 'test'} DGraph views

# 2. Stochastic periodicity: k=4 SBM distributions with p_in=0.9
sto_data = DGData.from_tgrab('tgrab-periodicity-sto-k4-n1-p0.9', seed=0)

# 3. Delayed Cause-and-Effect: transductive (3-way) vs Table 4 inductive (4-way)
ce_trans = DGData.from_tgrab('tgrab-cause-effect-l16', seed=0)

ce_ind = DGData.from_tgrab(
    'tgrab-cause-effect-l16',
    p=0.002,
    test_inductive_ratio=0.1,
    test_inductive_node_ratio=0.1,
    p_inductive=0.02,
    seed=0,
)
ce_meta = get_tgrab_metadata(ce_ind)
ce_splits = slice_tgrab_splits(ce_ind)  # {'train', 'val', 'test', 'test_inductive'}
# Scheduled inductive warm-up: eval starts at test_inductive_start + lag
ind_eval_start = ce_meta.eval_start_for('test_inductive')

# 4. Long-Range Spatio-Temporal: lag=4, distance=2, P=3 paths
lr_data = DGData.from_tgrab('tgrab-long-range-l4-d2', seed=0)
```

> **Note (Configured `meta.num_nodes` vs. observed `DGData.num_nodes`)**: TGM's `DGData.num_nodes` is computed from observed event IDs (`max(observed_id) + 1`), not from a fixed graph size. When `include_node_features=False` and a sparse draw leaves high-ID nodes isolated (e.g., `DGData.from_tgrab('tgrab-periodicity-det-k2-n1', seed=10, include_node_features=False)`), `data.num_nodes` can be strictly smaller than the configured node count $N$ (e.g., `99` instead of `100`). Always use `get_tgrab_metadata(data).num_nodes` (or `TGRABEvaluator.from_metadata(meta)`) when sizing node tables or evaluation pair grids.

> **Note (`slice_tgrab_splits` vs. `DGData.split()`)**: All T-GRAB generators attach a canonical `TGRABSplit` (a `MultiTemporalSplit` subclass carrying `TGRABMetadata`). Calling `data.split()` materializes separate `DGData` splits whose observed timestamp span shrinks to `[min_edge_time, max_edge_time]`, and raises `EmptyGraphError` (naming the empty split) if any split interval has zero edges. For snapshot-aligned T-GRAB evaluation, prefer `slice_tgrab_splits(data)`, which returns bounded `DGraph.slice_time(start, end)` views preserving leading/trailing empty snapshots and completely empty splits. Custom split overrides remain supported via `data.split(custom_strategy)`.

> **Note**: Unlike TGB datasets, T-GRAB datasets are generated deterministically on the fly using an isolated `numpy.random.Generator(seed)` (never mutating global RNG state), emit both `(u, v)` and `(v, u)` by default (`undirected=True`), and attach identity `static_node_x` ($I_N$) and constant `1.0` `edge_x`.

## DTDG vs CTDG Data Loading

All T-GRAB generators default to `time_delta='s'` with integer snapshot timestamps $t \in \{0, 1, \dots, T-1\}$. Empty snapshots emit zero edge events rather than injecting fake `(0, 0)` self-loops. Use bounded views from `slice_tgrab_splits` to iterate cleanly:

```python
from tgm.data import DGData, DGDataLoader
from tgm.data.tgrab import slice_tgrab_splits

full_data = DGData.from_tgrab('tgrab-long-range-l4-d2', seed=0)

# Canonical DTDG mode for T-GRAB evaluation:
# bounded slice_tgrab_splits views preserve leading/trailing/interior empty snapshots
splits = slice_tgrab_splits(full_data)
test_dg = splits['test']
dtdg_loader = DGDataLoader(
    test_dg, batch_size=test_dg.time_delta.value, batch_unit=test_dg.time_delta.unit,
    on_empty=None,
)

# CTDG event streaming on the same view, for use outside benchmark evaluation
ctdg_loader = DGDataLoader(test_dg, batch_size=200, batch_unit='r')
```

> **Use one complete snapshot per evaluation batch.** Event-count batching can split a timestamp across batches and skips empty snapshots. Follow the snapshot protocol in Section 2 of the paper by scoring all candidate pairs before updating the model. For the default one-second snapshots, use `batch_size=1, batch_unit='s', on_empty=None`. For custom time units, match the loader to the graph's time delta as shown above.

## Evaluating with `TGRABEvaluator`

T-GRAB evaluates dynamic link prediction via snapshot-averaged binary F1 (threshold `>= 0.5`, `zero_division=0.0`) over task-specific directed candidate pairs:

- **Periodicity** uses all $N(N - 1)$ off-diagonal pairs. When $k > 1$, **change-point F1** covers pattern transitions (`timestamp > 0 and timestamp % n == 0`). A single pattern has no transitions.
- **Cause-and-Effect** and **Long-Range**: all $2(N - 1)$ off-diagonal pairs incident to node `0`.

The canonical evaluation flow uses `get_tgrab_metadata`, `slice_tgrab_splits`, `TGRABEvaluator.from_metadata`, and `eval_start_time = meta.eval_start_for(split_name)` so warm-up snapshots still update online state without polluting scores:

```python
from tgm.data import DGData, DGDataLoader
from tgm.data.tgrab import (
    TGRABEvaluator,
    build_tgrab_targets,
    get_tgrab_metadata,
    slice_tgrab_splits,
)
from tgm.nn import EdgeBankPredictor

dataset = 'tgrab-cause-effect-l16'
full_data = DGData.from_tgrab(
    dataset,
    p=0.002,
    test_inductive_ratio=0.1,
    test_inductive_node_ratio=0.1,
    p_inductive=0.02,
    seed=0,
)
meta = get_tgrab_metadata(full_data)
splits = slice_tgrab_splits(full_data)

train_batch = splits['train'].materialize(materialize_features=False)
model = EdgeBankPredictor(
    train_batch.edge_src,
    train_batch.edge_dst,
    train_batch.edge_time,
    N=meta.num_nodes,
    memory_mode='unlimited',
)
evaluator = TGRABEvaluator.from_metadata(meta, threshold=0.5)
eval_src, eval_dst = evaluator.eval_pairs()

for split_name in ('val', 'test', 'test_inductive'):
    evaluator.reset()
    split_dg = splits[split_name]
    eval_start_time = meta.eval_start_for(split_name)
    loader = DGDataLoader(
        split_dg, batch_size=split_dg.time_delta.value, batch_unit=split_dg.time_delta.unit,
        on_empty=None,
    )

    model.advance_time(split_dg.start_time - 1)
    for timestamp, batch in enumerate(loader, start=split_dg.start_time):
        if timestamp >= eval_start_time:
            y_pred = model(eval_src, eval_dst)
            y_true = build_tgrab_targets(
                eval_src, eval_dst, batch.edge_src, batch.edge_dst, meta.num_nodes
            )
            evaluator.update(y_pred, y_true, timestamp=timestamp)
        if batch.edge_src.numel() > 0:
            model.update(batch.edge_src, batch.edge_dst, batch.edge_time)
        else:
            model.advance_time(timestamp)

    print(split_name, evaluator.compute())
```

## Benchmark Comparability & Protocol Notes

When comparing numbers against published T-GRAB tables or upstream scripts, note three explicit protocol differences:

1. **Paper-text defaults vs. upstream scripts & HuggingFace release (`Gilestel/T-GRAB`)**:
    - **Cause-and-Effect** defaults to the paper's `p=0.01` and 80/10/10 transductive split. The upstream scripts and [released datasets](https://huggingface.co/datasets/Gilestel/T-GRAB) use `p=0.002` and a 70/10/10/10 split with 90 transductive and 10 inductive base nodes. Use `test_inductive_ratio=0.1`, `test_inductive_node_ratio=0.1` and `p_inductive=0.02` with `p=0.002` for these parameters. The release includes sentinel self-loops on empty snapshots (106 rows for lag 1). TGM omits these rows and resets causal history at the inductive boundary.
    - **Long-Range** defaults to `num_nodes=102` (100 intermediate nodes plus target node `0` and source node `1`). Pass `num_nodes=100` to match the 98 intermediate nodes in the released data. To evaluate the original events, apply the CSV split masks explicitly when loading with `DGData.from_csv` or `DGData.from_pandas`. These loaders do not infer the benchmark splits.
2. **Online vs. frozen EdgeBank memory**: `examples/linkproppred/tgrab/edgebank.py` updates EdgeBank memory online after each snapshot across `val`, `test`, and `test_inductive` (including during warm-up), following the general online predict-then-update protocol of Paper §2. By contrast, upstream `T-GRAB/train/CTDG/link_pred/edgebank.py` kept EdgeBank memory frozen after the training split.
3. **Eligible empty-snapshot scoring convention**: `TGRABEvaluator` scores every eligible snapshot at or after `eval_start_for(split_name)`—including empty snapshots—using `zero_division=0.0`, matching upstream DTDG and EdgeBank evaluation. Note that the upstream CTDG neural trainer (`MemoryNodeTrainer`) additionally skips snapshots where memory node `0` has no active edges.

## Running Pre-packaged Scripts

### EdgeBank Baseline

Run the pre-packaged `EdgeBank` baseline on any T-GRAB dataset:

```bash
python examples/linkproppred/tgrab/edgebank.py \
    --dataset tgrab-periodicity-det-k2-n1 \
    --memory-mode unlimited \
    --seed 1337
```

For the four-way Cause-and-Effect configuration, pass `--inductive`. In fixed-window mode, every completed snapshot advances the window, including empty steps during warm-up. A prediction at time $t$ uses the window ending at $t-1$.

```bash
python examples/linkproppred/tgrab/edgebank.py \
    --dataset tgrab-cause-effect-l256 \
    --inductive \
    --memory-mode fixed --window-ratio 0.001 \
    --seed 0
```

### Fast Correctness Verification Script

The verification script checks all 20 exact long-range edge counts in Table 5, statistical expectations for selected random datasets, and structural invariants across all four families. It also checks scheduled snapshot iteration, empty splits, the configured node count without features, and inductive warm-up against an independent online EdgeBank reference. These checks require no model training.

```bash
uv run python examples/linkproppred/tgrab/verify_tgrab.py
```

## References

1. [T-GRAB: A Synthetic Diagnostic Benchmark for Learning on Temporal Graphs](https://arxiv.org/abs/2507.10183) (KDD '26, DOI: [`10.1145/3770854.3785699`](https://doi.org/10.1145/3770854.3785699)).
