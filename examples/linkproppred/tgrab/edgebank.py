"""EdgeBank baseline example on the T-GRAB synthetic benchmark.

Protocol notes:
    - **Online memory updates**: Follows the general online predict-then-update
      protocol of T-GRAB Paper §2, updating EdgeBank memory with observed edges
      after scoring each snapshot throughout validation, test, and inductive
      test splits (including during warm-up snapshots). This differs from the
      upstream ``T-GRAB/train/CTDG/link_pred/edgebank.py`` script, which kept
      EdgeBank memory frozen after training.
    - **Snapshot alignment & warm-up gating**: Uses ``slice_tgrab_splits()``
      bounded ``DGraph.slice_time(start, end)`` views with
      ``DGDataLoader(..., batch_size=1, batch_unit='s', on_empty=None)`` so
      every scheduled snapshot—including leading/trailing empty snapshots—is
      iterated in exact chronological order. Warm-up snapshots before
      ``metadata.eval_start_for(split_name)`` (e.g. the first ``lag`` snapshots
      of ``test_inductive``) still update EdgeBank memory without being scored.
    - **Empty-snapshot scoring**: Eligible empty snapshots (at or after
      ``eval_start_time``) are scored with ``zero_division=0.0``, matching
      upstream DTDG and EdgeBank evaluation. Fixed windows advance after
      every snapshot, including empty ones. The upstream CTDG neural
      ``MemoryNodeTrainer`` additionally skips snapshots where memory node ``0``
      has no active edges.
    - **Default vs. inductive hyperparameters**: Without ``--inductive``,
      ``DGData.from_tgrab()`` uses the paper-text defaults (e.g. Cause-and-Effect
      ``p=0.01`` with an 80/10/10 transductive split). Passing ``--inductive``
      enables the Table 4 / upstream-script / HuggingFace release Cause-and-Effect
      4-way inductive parameters (``p=0.002``, 70/10/10/10 split,
      ``test_inductive_node_ratio=0.1``, ``p_inductive=0.02``).
"""

import argparse
from typing import Dict, Optional

from tqdm import tqdm

from tgm.data import DGData, DGDataLoader
from tgm.data.tgrab import (
    TGRABEvaluator,
    build_tgrab_targets,
    get_tgrab_metadata,
    slice_tgrab_splits,
)
from tgm.nn import EdgeBankPredictor
from tgm.util.logging import enable_logging, log_latency, log_metric
from tgm.util.seed import seed_everything

parser = argparse.ArgumentParser(
    description='EdgeBank T-GRAB Example',
    formatter_class=argparse.ArgumentDefaultsHelpFormatter,
)
parser.add_argument('--seed', type=int, default=1337, help='random seed to use')
parser.add_argument(
    '--dataset',
    type=str,
    default='tgrab-periodicity-det-k2-n1',
    help='T-GRAB dataset name',
)
parser.add_argument('--window-ratio', type=float, default=0.15, help='Window ratio')
parser.add_argument('--pos-prob', type=float, default=1.0, help='Positive edge prob')
parser.add_argument(
    '--memory-mode',
    type=str,
    default='unlimited',
    choices=['unlimited', 'fixed'],
    help='Memory mode',
)
parser.add_argument(
    '--threshold',
    type=float,
    default=0.5,
    help='Classification probability threshold for F1 evaluation',
)
parser.add_argument(
    '--inductive',
    action='store_true',
    help=(
        'Enable Table 4 / upstream-release 4-way inductive Cause-and-Effect '
        'parameters (p=0.002, 70/10/10/10 split, p_inductive=0.02)'
    ),
)
parser.add_argument(
    '--log-file-path', type=str, default=None, help='Optional path to write logs'
)


@log_latency
def eval_split(
    loader: DGDataLoader,
    model: EdgeBankPredictor,
    evaluator: TGRABEvaluator,
    num_nodes: int,
    eval_start_time: Optional[int] = None,
) -> Dict[str, float]:
    """Evaluate EdgeBank online over every scheduled snapshot in a split.

    Iterates every snapshot in ``[start_time, end_time + 1)``. Snapshots before
    ``eval_start_time`` act as pure warm-up: prediction and metric scoring are
    skipped, while non-empty batches still update EdgeBank memory online.
    Eligible empty snapshots at or after ``eval_start_time`` are kept and
    scored with ``zero_division=0.0`` (matching upstream DTDG and EdgeBank).
    """
    evaluator.reset()
    eval_src, eval_dst = evaluator.eval_pairs()
    start_time = loader.dgraph.start_time
    assert start_time is not None, 'Bounded T-GRAB split view must define start_time'

    # The training split may end with empty snapshots. At prediction time t,
    # the last completed snapshot is t - 1, even if no edges arrived then.
    model.advance_time(start_time - 1)
    for timestamp, batch in enumerate(tqdm(loader), start=start_time):
        # Predict and score only after split warm-up; EdgeBankPredictor.__call__
        # is stateless so skipping prediction during warm-up is exact.
        if eval_start_time is None or timestamp >= eval_start_time:
            y_pred = model(eval_src, eval_dst)
            y_true = build_tgrab_targets(
                eval_src, eval_dst, batch.edge_src, batch.edge_dst, num_nodes
            )
            evaluator.update(y_pred, y_true, timestamp=timestamp)

        # Online memory update (Paper §2): always ingest observed edges,
        # including throughout warm-up snapshots before eval_start_time.
        if batch.edge_src.numel() > 0:
            model.update(batch.edge_src, batch.edge_dst, batch.edge_time)
        else:
            model.advance_time(timestamp)

    return evaluator.compute()


def main() -> None:
    args = parser.parse_args()
    if args.inductive and not args.dataset.startswith('tgrab-cause-effect'):
        parser.error('--inductive requires a tgrab-cause-effect dataset')
    enable_logging(log_file_path=args.log_file_path)
    seed_everything(args.seed)

    # Without --inductive, Cause-and-Effect defaults follow the paper text
    # (p=0.01, 80/10/10). --inductive switches to the upstream script /
    # HuggingFace release parameters (p=0.002, 70/10/10/10, 90+10 base nodes).
    tgrab_kwargs = {'seed': args.seed}
    if args.inductive:
        tgrab_kwargs.update(
            {
                'p': 0.002,
                'test_inductive_ratio': 0.1,
                'test_inductive_node_ratio': 0.1,
                'p_inductive': 0.02,
            }
        )

    full_data = DGData.from_tgrab(args.dataset, **tgrab_kwargs)
    metadata = get_tgrab_metadata(full_data)
    num_nodes = metadata.num_nodes

    # Bounded DGraph.slice_time(start, end) views preserve every scheduled
    # snapshot, including leading/trailing empty snapshots in sparse splits.
    splits = slice_tgrab_splits(full_data)
    train_dg = splits['train']
    val_dg = splits['val']
    test_dg = splits['test']
    test_ind_dg = splits.get('test_inductive')

    # DTDG snapshot iteration: 1 snapshot per batch, preserving empty snapshots
    val_loader = DGDataLoader(val_dg, batch_size=1, batch_unit='s', on_empty=None)
    test_loader = DGDataLoader(test_dg, batch_size=1, batch_unit='s', on_empty=None)

    train_batch = train_dg.materialize(materialize_features=False)
    model = EdgeBankPredictor(
        train_batch.edge_src,
        train_batch.edge_dst,
        train_batch.edge_time,
        N=num_nodes,
        memory_mode=args.memory_mode,
        window_ratio=args.window_ratio,
        pos_prob=args.pos_prob,
    )

    evaluator = TGRABEvaluator.from_metadata(metadata, threshold=args.threshold)

    val_metrics = eval_split(
        val_loader,
        model,
        evaluator,
        num_nodes,
        eval_start_time=metadata.eval_start_for('val'),
    )
    log_metric('Validation F1', val_metrics['f1'])
    if 'change_point_f1' in val_metrics:
        log_metric('Validation Change-Point F1', val_metrics['change_point_f1'])

    test_metrics = eval_split(
        test_loader,
        model,
        evaluator,
        num_nodes,
        eval_start_time=metadata.eval_start_for('test'),
    )
    log_metric('Test F1', test_metrics['f1'])
    if 'change_point_f1' in test_metrics:
        log_metric('Test Change-Point F1', test_metrics['change_point_f1'])

    if test_ind_dg is not None:
        test_ind_loader = DGDataLoader(
            test_ind_dg, batch_size=1, batch_unit='s', on_empty=None
        )
        ind_metrics = eval_split(
            test_ind_loader,
            model,
            evaluator,
            num_nodes,
            eval_start_time=metadata.eval_start_for('test_inductive'),
        )
        log_metric('Inductive Test F1', ind_metrics['f1'])


if __name__ == '__main__':
    main()
