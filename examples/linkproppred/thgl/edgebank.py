import argparse

import numpy as np
import torch
from tgb.linkproppred.evaluate import Evaluator
from tqdm import tqdm

from tgm import DGraph
from tgm.constants import METRIC_TGB_LINKPROPPRED
from tgm.data import DGData, DGDataLoader
from tgm.hooks import HookManager, TGBTHGNegativeEdgeSamplerHook
from tgm.nn import EdgeBankPredictor
from tgm.util.logging import enable_logging, log_latency, log_metric
from tgm.util.seed import seed_everything

parser = argparse.ArgumentParser(
    description='EdgeBank LinkPropPred Example for heterogeneous graph',
    formatter_class=argparse.ArgumentDefaultsHelpFormatter,
)
parser.add_argument('--seed', type=int, default=1337, help='random seed to use')
parser.add_argument('--dataset', type=str, default='thgl-software', help='Dataset name')
parser.add_argument('--bsize', type=int, default=200, help='batch size')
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
    '--log-file-path', type=str, default=None, help='Optional path to write logs'
)

args = parser.parse_args()
enable_logging(log_file_path=args.log_file_path)


@log_latency
def eval(
    loader: DGDataLoader,
    model: EdgeBankPredictor,
    evaluator: Evaluator,
) -> float:
    perf_list = []

    # A timestamp can span several batches (and a batch several timestamps). To avoid
    # leaking edges from the query timestamp, edges are buffered and only committed to
    # memory once all queries of their timestamp have been answered.
    pending: list = []

    def _commit_pending() -> None:
        if pending:
            model.update(*(torch.cat(x) for x in zip(*pending)))
            pending.clear()

    for batch in tqdm(loader):
        _, counts = torch.unique_consecutive(batch.edge_time, return_counts=True)
        start = 0
        for count in counts.tolist():
            end = start + count
            if pending and batch.edge_time[start] != pending[-1][2][-1]:
                _commit_pending()

            for idx in range(start, end):
                neg_batch = batch.neg_batch_list[idx]
                query_src = batch.edge_src[idx].repeat(len(neg_batch) + 1)
                query_dst = torch.cat([batch.edge_dst[idx].unsqueeze(0), neg_batch])

                y_pred = model(query_src, query_dst)
                input_dict = {
                    'y_pred_pos': y_pred[0],
                    'y_pred_neg': y_pred[1:],
                    'eval_metric': [METRIC_TGB_LINKPROPPRED],
                }
                perf_list.append(evaluator.eval(input_dict)[METRIC_TGB_LINKPROPPRED])

            pending.append(
                (
                    batch.edge_src[start:end],
                    batch.edge_dst[start:end],
                    batch.edge_time[start:end],
                )
            )
            start = end

    # Memory carries over to the next split
    _commit_pending()

    return float(np.mean(perf_list))


seed_everything(args.seed)
evaluator = Evaluator(name=args.dataset)

data = DGData.from_tgb(args.dataset)
min_node = data.edge_index.min().int()
max_node = data.edge_index.max().int()

train_data, val_data, test_data = data.split()
train_dg = DGraph(train_data)
val_dg = DGraph(val_data)
test_dg = DGraph(test_data)

train_data = train_dg.materialize(materialize_features=False)

hm = HookManager(keys=['val', 'test'])
hm.register(
    'val',
    TGBTHGNegativeEdgeSamplerHook(
        args.dataset,
        split_mode='val',
        first_node_id=min_node,
        last_node_id=max_node,
        node_type=data.node_type,
    ),
)
hm.register(
    'test',
    TGBTHGNegativeEdgeSamplerHook(
        args.dataset,
        split_mode='test',
        first_node_id=min_node,
        last_node_id=max_node,
        node_type=data.node_type,
    ),
)

val_loader = DGDataLoader(val_dg, args.bsize, hook_manager=hm)
test_loader = DGDataLoader(test_dg, args.bsize, hook_manager=hm)

model = EdgeBankPredictor(
    train_data.edge_src,
    train_data.edge_dst,
    train_data.edge_time,
    memory_mode=args.memory_mode,
    window_ratio=args.window_ratio,
    pos_prob=args.pos_prob,
    backend='lookup',  # Dense backend needs O(N^2) memory
)

with hm.activate('val'):
    val_mrr = eval(val_loader, model, evaluator)
    log_metric(f'Validation {METRIC_TGB_LINKPROPPRED}', val_mrr)

with hm.activate('test'):
    test_mrr = eval(test_loader, model, evaluator)
    log_metric(f'Test {METRIC_TGB_LINKPROPPRED}', test_mrr)
