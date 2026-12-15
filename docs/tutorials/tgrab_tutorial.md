# T-GRAB Benchmark Tutorial

[`T-GRAB`](https://arxiv.org/abs/2507.10183) (Temporal Graph Reasoning Benchmark, KDD '26) is natively supported in `TGM` with pure NumPy/PyTorch synthetic generators—no extra downloads or third-party dependencies required.

This tutorial introduces the four T-GRAB task families, shows how to generate datasets via `DGData.from_tgrab`, load them in both discrete-time (DTDG) and continuous-time (CTDG) modes, evaluate predictions with `TGRABEvaluator`, and run the pre-packaged baseline and verification scripts.

## T-GRAB Task Families

T-GRAB isolates fundamental temporal and spatio-temporal reasoning capabilities in dynamic link prediction across four synthetic task families:

| Task Family | Dataset Pattern | Default $N$ | Snapshots $T$ | Default Split | Evaluation Pairs |
| --- | --- | :---: | :---: | --- | --- |
| **Deterministic Periodicity** ($\mathcal{P}^{\text{det}}(k, n)$) | `tgrab-periodicity-det[-k{k}-n{n}]` | 100 | $48kn$ | 40 / 4 / 4 periods (`TemporalSplit`) | All $N(N-1)$ off-diagonal pairs |
| **Stochastic Periodicity** ($\mathcal{P}^{\text{sto}}(k, n)$) | `tgrab-periodicity-sto[-k{k}-n{n}][-p{p_in}]` | 100 | $48kn$ | 40 / 4 / 4 periods (`TemporalSplit`) | All $N(N-1)$ off-diagonal pairs |
| **Delayed Cause-and-Effect** ($\mathcal{C}\mathcal{E}(\ell)$) | `tgrab-cause-effect[-l{lag}]` | 101 | $4000 + \ell$ | 80 / 10 / 10 (`TemporalSplit`) or 70 / 10 / 10 / 10 (`MultiTemporalSplit`) | $2(N-1)$ pairs incident to node `0` |
| **Long-Range Spatio-Temporal** ($\mathcal{L}\mathcal{R}_P(\ell, d)$) | `tgrab-long-range[-l{lag}-d{distance}][-p{num_paths}]` | 102 | $4000 + \ell$ | 80 / 10 / 10 (`TemporalSplit`) | $2(N-1)$ pairs incident to node `0` |

1. **Deterministic Periodicity**: Independently samples $k$ Erdős–Rényi graphs $G^{(1)}, \dots, G^{(k)} \sim \text{ER}(N, p)$ and cycles through them with each pattern repeated $n$ consecutive snapshots ($i_t = \lfloor t / n \rfloor \bmod k$). Tests counting ($k=2$, varying $n$) and pattern memorization ($n=1$, varying $k$).
2. **Stochastic Periodicity**: Cycles through $k$ balanced 3-community Stochastic Block Model (SBM) distributions ($p_{\text{in}} \in \{0.5, 0.9\}$, $p_{\text{out}} = 0.01$), sampling a fresh graph at every snapshot $t$. Tests tracking periodic distributional shifts rather than memorizing exact edges.
3. **Delayed Cause-and-Effect**: At each snapshot $t$, base nodes $\{1, \dots, N-1\}$ form a random cause graph $G_t^{(c)} \sim \text{ER}(N-1, p)$. For $t \ge \ell$, every node active in $G_{t-\ell}^{(c)}$ connects to the memory node `0`. Passing `test_inductive_ratio > 0` partitions base nodes into disjoint transductive and inductive pools and appends a 4th inductive test split via `MultiTemporalSplit` with a clean causal buffer reset (zero transductive leakage).
4. **Long-Range Spatio-Temporal**: At every snapshot $t$ (including $t = 0$), $P$ vertex-disjoint paths of length $d$ are sampled uniformly without replacement from intermediate nodes $\{2, \dots, N-1\}$ starting at source node `1`. For $t \ge \ell$, target node `0` connects to the $P$ path endpoints from snapshot $t - \ell$.

## Loading T-GRAB Datasets

Generate any T-GRAB benchmark dataset directly with `DGData.from_tgrab`:

```python
from tgm.data import DGData

# 1. Deterministic periodicity: k=2 patterns repeated n=4 snapshots each
det_data = DGData.from_tgrab('tgrab-periodicity-det-k2-n4', seed=0)
train_data, val_data, test_data = det_data.split()

# 2. Stochastic periodicity: k=4 SBM distributions with p_in=0.9
sto_data = DGData.from_tgrab('tgrab-periodicity-sto-k4-n1-p0.9', seed=0)

# 3. Delayed Cause-and-Effect: transductive (3-way) vs Table 4 inductive (4-way)
ce_trans = DGData.from_tgrab('tgrab-cause-effect-l16', seed=0)
train_ce, val_ce, test_ce = ce_trans.split()

ce_ind = DGData.from_tgrab(
    'tgrab-cause-effect-l16',
    p=0.002,
    test_inductive_ratio=0.1,
    test_inductive_node_ratio=0.1,
    p_inductive=0.02,
    seed=0,
)
train_i, val_i, test_i, test_inductive = ce_ind.split()

# 4. Long-Range Spatio-Temporal: lag=4, distance=2, P=3 paths
lr_data = DGData.from_tgrab('tgrab-long-range-l4-d2', seed=0)
```

> **Note**: Unlike TGB datasets, T-GRAB datasets are generated deterministically on the fly using an isolated `numpy.random.Generator(seed)` (never mutating global RNG state), emit both `(u, v)` and `(v, u)` by default (`undirected=True`), attach identity `static_node_x` ($I_N$) and constant `1.0` `edge_x`, and allow overriding their default split via `data.split(custom_strategy)`.

## DTDG vs CTDG Data Loading

All T-GRAB generators default to `time_delta='s'` with integer snapshot timestamps $t \in \{0, 1, \dots, T-1\}$. Empty snapshots emit zero edge events rather than injecting fake `(0, 0)` self-loops. This enables seamless iteration in **both** paradigms using `DGraph` and `DGDataLoader`:

```python
from tgm import DGraph
from tgm.data import DGData, DGDataLoader

full_data = DGData.from_tgrab('tgrab-long-range-l4-d2', seed=0)
train_data, val_data, test_data = full_data.split()
test_dg = DGraph(test_data)

# DTDG mode: exactly 1 snapshot per batch, preserving empty snapshots
dtdg_loader = DGDataLoader(
    test_dg, batch_size=1, batch_unit='s', on_empty=None
)

# CTDG mode: fixed-size event batches ordered chronologically
ctdg_loader = DGDataLoader(
    test_dg, batch_size=200, batch_unit='r'
)
```

## Evaluating with `TGRABEvaluator`

T-GRAB evaluates dynamic link prediction via snapshot-averaged binary F1 (threshold `>= 0.5`, `zero_division=0.0`) over task-specific directed candidate pairs:

- **Periodicity**: all $N(N - 1)$ off-diagonal pairs, plus **change-point F1** at pattern transitions (`timestamp > 0 and timestamp % n == 0`).
- **Cause-and-Effect** and **Long-Range**: all $2(N - 1)$ off-diagonal pairs incident to node `0`.

```python
from tgm import DGraph
from tgm.data import DGData, DGDataLoader
from tgm.data.tgrab import TGRABEvaluator, build_tgrab_targets
from tgm.nn import EdgeBankPredictor

dataset = 'tgrab-periodicity-det-k2-n4'
full_data = DGData.from_tgrab(dataset, seed=0)
num_nodes = int(full_data.static_node_x.shape[0])
train_data, val_data, test_data = full_data.split()

train_dg = DGraph(train_data)
test_dg = DGraph(test_data)
test_loader = DGDataLoader(test_dg, batch_size=1, batch_unit='s', on_empty=None)

train_batch = train_dg.materialize(materialize_features=False)
model = EdgeBankPredictor(
    train_batch.edge_src,
    train_batch.edge_dst,
    train_batch.edge_time,
    N=num_nodes,
    memory_mode='unlimited',
)

evaluator = TGRABEvaluator(
    task=dataset, num_nodes=num_nodes, threshold=0.5, period_repeat=4
)
eval_src, eval_dst = evaluator.eval_pairs()

for timestamp, batch in enumerate(test_loader, start=test_dg.start_time):
    y_pred = model(eval_src, eval_dst)
    y_true = build_tgrab_targets(
        eval_src, eval_dst, batch.edge_src, batch.edge_dst, num_nodes
    )
    evaluator.update(y_pred, y_true, timestamp=timestamp)
    if batch.edge_src.numel() > 0:
        model.update(batch.edge_src, batch.edge_dst, batch.edge_time)

print(evaluator.compute())
# {'f1': ..., 'precision': ..., 'recall': ..., 'accuracy': ..., 'change_point_f1': ...}
```

## Running Pre-packaged Scripts

### EdgeBank Baseline

Run the pre-packaged `EdgeBank` baseline on any T-GRAB dataset:

```bash
python examples/linkproppred/tgrab/edgebank.py \
    --dataset tgrab-periodicity-det-k2-n1 \
    --memory-mode unlimited \
    --seed 1337
```

Try fixed-window memory or inductive Cause-and-Effect evaluation:

```bash
python examples/linkproppred/tgrab/edgebank.py \
    --dataset tgrab-cause-effect-l1 \
    --memory-mode fixed \
    --window-ratio 0.01 \
    --inductive
```

### Fast Correctness Verification Script

TGM also ships a fast (<10s), zero-ML-training verification script that validates all paper Tables 1/3/4/5 & Appendix E.2 shapes and edge counts, exact mathematical invariants across all four task families, DTDG + CTDG loader compatibility, and exact oracle `F1 == 1.0`:

```bash
uv run python examples/linkproppred/tgrab/verify_tgrab.py
```

## References

1. [T-GRAB: A Synthetic Diagnostic Benchmark for Learning on Temporal Graphs](https://arxiv.org/abs/2507.10183) (KDD '26, DOI: [`10.1145/3770854.3785699`](https://doi.org/10.1145/3770854.3785699)).
