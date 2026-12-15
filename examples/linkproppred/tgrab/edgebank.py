import argparse
import re
from typing import Dict, Optional

from tqdm import tqdm

from tgm import DGraph
from tgm.data import DGData, DGDataLoader
from tgm.data.tgrab import TGRABEvaluator, build_tgrab_targets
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
    help='Enable Table 4 inductive 4-way split (for tgrab-cause-effect datasets)',
)
parser.add_argument(
    '--log-file-path', type=str, default=None, help='Optional path to write logs'
)


def _infer_period_repeat(dataset_name: str) -> Optional[int]:
    if not dataset_name.startswith('tgrab-periodicity'):
        return None
    match = re.search(r'-n(\d+)', dataset_name)
    return int(match.group(1)) if match is not None else 1


@log_latency
def eval_split(
    loader: DGDataLoader,
    model: EdgeBankPredictor,
    evaluator: TGRABEvaluator,
    num_nodes: int,
) -> Dict[str, float]:
    evaluator.reset()
    eval_src, eval_dst = evaluator.eval_pairs()
    start_time = loader.dgraph.start_time

    for timestamp, batch in enumerate(tqdm(loader), start=start_time):
        y_pred = model(eval_src, eval_dst)
        y_true = build_tgrab_targets(
            eval_src, eval_dst, batch.edge_src, batch.edge_dst, num_nodes
        )
        evaluator.update(y_pred, y_true, timestamp=timestamp)
        if batch.edge_src.numel() > 0:
            model.update(batch.edge_src, batch.edge_dst, batch.edge_time)

    return evaluator.compute()


def main() -> None:
    args = parser.parse_args()
    enable_logging(log_file_path=args.log_file_path)
    seed_everything(args.seed)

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
    num_nodes = (
        int(full_data.static_node_x.shape[0])
        if full_data.static_node_x is not None
        else full_data.num_nodes
    )

    splits = full_data.split()
    train_data, val_data, test_data = splits[0], splits[1], splits[2]
    test_ind_data = splits[3] if len(splits) > 3 else None

    train_dg = DGraph(train_data)
    val_dg = DGraph(val_data)
    test_dg = DGraph(test_data)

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

    evaluator = TGRABEvaluator(
        task=args.dataset,
        num_nodes=num_nodes,
        threshold=args.threshold,
        period_repeat=_infer_period_repeat(args.dataset),
    )

    val_metrics = eval_split(val_loader, model, evaluator, num_nodes)
    log_metric('Validation F1', val_metrics['f1'])
    if 'change_point_f1' in val_metrics:
        log_metric('Validation Change-Point F1', val_metrics['change_point_f1'])

    test_metrics = eval_split(test_loader, model, evaluator, num_nodes)
    log_metric('Test F1', test_metrics['f1'])
    if 'change_point_f1' in test_metrics:
        log_metric('Test Change-Point F1', test_metrics['change_point_f1'])

    if test_ind_data is not None:
        test_ind_dg = DGraph(test_ind_data)
        test_ind_loader = DGDataLoader(
            test_ind_dg, batch_size=1, batch_unit='s', on_empty=None
        )
        ind_metrics = eval_split(test_ind_loader, model, evaluator, num_nodes)
        log_metric('Inductive Test F1', ind_metrics['f1'])


if __name__ == '__main__':
    main()
