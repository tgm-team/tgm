import argparse

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tgb.nodeproppred.evaluate import Evaluator
from tqdm import tqdm

from tgm import DGraph
from tgm.constants import METRIC_TGB_NODEPROPPRED, PADDED_NODE_ID
from tgm.data import DGData, DGDataLoader
from tgm.hooks import DeduplicationHook, HookManager, RecencyNeighborHook
from tgm.nn import MemoryUpdate, NodePredictor, TGNv2Memory
from tgm.nn.encoder.tgn import (
    EncodeIndexMessage,
    GraphAttentionEmbedding,
    LastAggregator,
)
from tgm.util.logging import enable_logging, log_gpu, log_latency, log_metric
from tgm.util.seed import seed_everything

parser = argparse.ArgumentParser(
    description='TGNv2 NodePropPred Example',
    formatter_class=argparse.ArgumentDefaultsHelpFormatter,
)
parser.add_argument('--seed', type=int, default=1337, help='random seed to use')
parser.add_argument('--dataset', type=str, default='tgbn-trade', help='Dataset name')
parser.add_argument('--bsize', type=int, default=200, help='batch size')
parser.add_argument('--device', type=str, default='cpu', help='torch device')
parser.add_argument('--epochs', type=int, default=50, help='number of epochs')
parser.add_argument('--lr', type=float, default=0.001, help='learning rate')
parser.add_argument(
    '--lr-scheduler',
    type=str,
    default='none',
    choices=['none', 'step'],
    help='learning rate schedule (TGNv2 paper uses step on tgbn-trade)',
)
parser.add_argument(
    '--lr-step-size', type=int, default=250, help='StepLR step size (epochs)'
)
parser.add_argument('--lr-gamma', type=float, default=0.5, help='StepLR decay factor')
parser.add_argument('--time-dim', type=int, default=100, help='time encoding dimension')
parser.add_argument('--embed-dim', type=int, default=100, help='attention dimension')
parser.add_argument('--memory-dim', type=int, default=100, help='memory dimension')
parser.add_argument(
    '--index-dim',
    type=int,
    default=None,
    help='source-target node ID encoding dimension; defaults to memory_dim',
)
parser.add_argument(
    '--n-nbrs',
    type=int,
    nargs='+',
    default=[10],
    help='num sampled nbrs at each hop',
)
parser.add_argument(
    '--time-gran',
    type=str,
    default=None,
    help='raw time granularity for dataset',
)
parser.add_argument(
    '--log-file-path', type=str, default=None, help='Optional path to write logs'
)

args = parser.parse_args()
enable_logging(log_file_path=args.log_file_path)


@log_gpu
@log_latency
def train(
    loader: DGDataLoader,
    memory: nn.Module,
    encoder: nn.Module,
    decoder: nn.Module,
    opt: torch.optim.Optimizer,
) -> float:
    memory.train()
    encoder.train()
    decoder.train()
    total_loss = 0

    perf_list = []
    memory.reset_state()
    for batch in tqdm(loader):
        opt.zero_grad()
        y_labels = batch.node_y
        has_edges = len(batch.edge_src) > 0

        # In parity mode, edges up to and including the label timestamp are
        # ingested into memory before predicting, matching TGB's process_edges.
        if has_edges:
            memory.update_state(
                MemoryUpdate(
                    src=batch.edge_src,
                    dst=batch.edge_dst,
                    t=batch.edge_time,
                    raw_msg=batch.edge_x.float(),
                )
            )

        if y_labels is not None:
            nbr_nodes = batch.nbr_nids[0].flatten()
            nbr_mask = nbr_nodes != PADDED_NODE_ID

            num_nbrs = len(nbr_nodes) // (len(batch.node_y_nids))
            src_nodes = torch.cat(
                [
                    batch.node_y_nids.repeat_interleave(num_nbrs),
                ]
            )
            # Neighbors are the message sources (row 0); seeds aggregate them (row 1)
            nbr_edge_index = torch.stack(
                [
                    batch.global_to_local(nbr_nodes[nbr_mask]),
                    batch.global_to_local(src_nodes[nbr_mask]),
                ]
            ).to(dtype=torch.int64)

            nbr_edge_time = batch.nbr_edge_time[0].flatten()[nbr_mask]
            nbr_edge_x = batch.nbr_edge_x[0].flatten(0, -2).float()[nbr_mask]

            z, last_update = memory(batch.unique_nids)
            z = encoder(z, last_update, nbr_edge_index, nbr_edge_time, nbr_edge_x)

            inv_src = batch.global_to_local(batch.node_y_nids)
            y_pred = decoder(z[inv_src])
            loss = F.cross_entropy(y_pred, y_labels)
            loss.backward()
            opt.step()
            total_loss += float(loss)

            # One NDCG per label timestamp, matching TGB's total_score / num_label_ts
            for ts in torch.unique(batch.node_y_time):
                ts_mask = batch.node_y_time == ts
                input_dict = {
                    'y_true': y_labels[ts_mask],
                    'y_pred': y_pred[ts_mask],
                    'eval_metric': [METRIC_TGB_NODEPROPPRED],
                }
                perf = evaluator.eval(input_dict)[METRIC_TGB_NODEPROPPRED]
                perf_list.append(perf)

        memory.detach()

    return total_loss, float(np.mean(perf_list))


@log_gpu
@log_latency
@torch.no_grad()
def eval(
    loader: DGDataLoader,
    memory: nn.Module,
    encoder: nn.Module,
    decoder: nn.Module,
    evaluator: Evaluator,
) -> float:
    memory.eval()
    encoder.eval()
    decoder.eval()
    perf_list = []

    for batch in tqdm(loader):
        y_labels = batch.node_y
        has_edges = len(batch.edge_src) > 0

        if has_edges:
            memory.update_state(
                MemoryUpdate(
                    src=batch.edge_src,
                    dst=batch.edge_dst,
                    t=batch.edge_time,
                    raw_msg=batch.edge_x.float(),
                )
            )

        if y_labels is not None:
            nbr_nodes = batch.nbr_nids[0].flatten()
            nbr_mask = nbr_nodes != PADDED_NODE_ID

            num_nbrs = len(nbr_nodes) // (len(batch.node_y_nids))
            src_nodes = torch.cat(
                [
                    batch.node_y_nids.repeat_interleave(num_nbrs),
                ]
            )
            # Neighbors are the message sources (row 0); seeds aggregate them (row 1)
            nbr_edge_index = torch.stack(
                [
                    batch.global_to_local(nbr_nodes[nbr_mask]),
                    batch.global_to_local(src_nodes[nbr_mask]),
                ]
            ).to(dtype=torch.int64)

            nbr_edge_time = batch.nbr_edge_time[0].flatten()[nbr_mask]
            nbr_edge_x = batch.nbr_edge_x[0].flatten(0, -2).float()[nbr_mask]

            z, last_update = memory(batch.unique_nids)
            z = encoder(z, last_update, nbr_edge_index, nbr_edge_time, nbr_edge_x)

            inv_src = batch.global_to_local(batch.node_y_nids)
            y_pred = decoder(z[inv_src])

            # One NDCG per label timestamp, matching TGB's total_score / num_label_ts
            for ts in torch.unique(batch.node_y_time):
                ts_mask = batch.node_y_time == ts
                input_dict = {
                    'y_true': y_labels[ts_mask],
                    'y_pred': y_pred[ts_mask],
                    'eval_metric': [METRIC_TGB_NODEPROPPRED],
                }
                perf_list.append(evaluator.eval(input_dict)[METRIC_TGB_NODEPROPPRED])

    return float(np.mean(perf_list))


seed_everything(args.seed)
evaluator = Evaluator(name=args.dataset)

full_data = DGData.from_tgb(args.dataset)
train_data, val_data, test_data = full_data.split()

if args.time_gran is not None:
    train_data = train_data.discretize(args.time_gran)
    val_data = val_data.discretize(args.time_gran)
    test_data = test_data.discretize(args.time_gran)

train_dg = DGraph(train_data, device=args.device)
val_dg = DGraph(val_data, device=args.device)
test_dg = DGraph(test_data, device=args.device)

num_classes = train_dg.node_y_dim

nbr_hook = RecencyNeighborHook(
    num_nbrs=args.n_nbrs,
    num_nodes=full_data.num_nodes,
    seed_nodes_keys=['node_y_nids'],
    seed_times_keys=['node_y_time'],
    update_buffers_before_sampling=True,
    inclusive_time_filter=True,
)

hm = HookManager(keys=['train', 'val', 'test'])
hm.register_shared(nbr_hook)
hm.register_shared(DeduplicationHook(seed_nodes_keys=['node_y_nids', 'nbr_nids']))

train_loader = DGDataLoader(
    train_dg, args.bsize, hook_manager=hm, count_node_labels=False
)
val_loader = DGDataLoader(val_dg, args.bsize, hook_manager=hm, count_node_labels=False)
test_loader = DGDataLoader(
    test_dg, args.bsize, hook_manager=hm, count_node_labels=False
)

index_dim = args.memory_dim if args.index_dim is None else args.index_dim
message_module = EncodeIndexMessage(
    test_dg.edge_x_dim,
    args.memory_dim,
    args.time_dim,
    index_dim,
)
memory = TGNv2Memory(
    full_data.num_nodes,
    test_dg.edge_x_dim,
    args.memory_dim,
    args.time_dim,
    index_dim,
    message_module=message_module,
    aggregator_module=LastAggregator(),
).to(args.device)
encoder = GraphAttentionEmbedding(
    in_channels=args.memory_dim,
    out_channels=args.embed_dim,
    msg_dim=test_dg.edge_x_dim,
    time_enc=memory.time_enc,
).to(args.device)
decoder = NodePredictor(
    in_dim=args.embed_dim, out_dim=num_classes, hidden_dim=args.embed_dim
).to(args.device)
opt = torch.optim.Adam(
    set(memory.parameters()) | set(encoder.parameters()) | set(decoder.parameters()),
    lr=args.lr,
)
scheduler = (
    torch.optim.lr_scheduler.StepLR(
        opt, step_size=args.lr_step_size, gamma=args.lr_gamma
    )
    if args.lr_scheduler == 'step'
    else None
)


best_epoch = 0
best_val = 0

for epoch in range(1, args.epochs + 1):
    with hm.activate('train'):
        loss, train_metric = train(train_loader, memory, encoder, decoder, opt)
    if scheduler is not None:
        scheduler.step()

    with hm.activate('val'):
        val_metric = eval(val_loader, memory, encoder, decoder, evaluator)

    if val_metric > best_val:
        best_val = val_metric
        best_epoch = epoch
        with hm.activate('test'):
            test_metric = eval(test_loader, memory, encoder, decoder, evaluator)
        log_metric(f'Test {METRIC_TGB_NODEPROPPRED}', test_metric, epoch=epoch)

    log_metric('Loss', loss, epoch=epoch)
    log_metric(f'Train {METRIC_TGB_NODEPROPPRED}', train_metric, epoch=epoch)
    log_metric(f'Validation {METRIC_TGB_NODEPROPPRED}', val_metric, epoch=epoch)

    if epoch < args.epochs:  # Reset hooks after each epoch, except last epoch
        hm.reset_state()


log_metric(
    f'Best Validation {METRIC_TGB_NODEPROPPRED}',
    best_val,
    epoch=best_epoch,
)
log_metric(f'Best Test {METRIC_TGB_NODEPROPPRED}', test_metric, epoch=best_epoch)
