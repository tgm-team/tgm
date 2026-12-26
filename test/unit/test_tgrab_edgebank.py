import sys

import pytest
import torch

from examples.linkproppred.tgrab import edgebank
from tgm import DGraph
from tgm.data import DGData, DGDataLoader
from tgm.data.tgrab import TGRABEvaluator
from tgm.nn import EdgeBankPredictor


@pytest.mark.parametrize('mode, expected', [('fixed', 0.0), ('unlimited', 1.0)])
@pytest.mark.parametrize('start', [3, 5])
def test_empty_steps_advance_edgebank_before_scoring(mode, expected, start):
    # The edge at t=2 expires after two empty steps, whether the gap occurs
    # inside the evaluation split or at the end of training.
    data = DGData.from_raw(
        edge_time=torch.tensor([0, 2, 5]),
        edge_index=torch.tensor([[1, 2], [0, 1], [0, 1]], dtype=torch.int32),
        time_delta='s',
    )
    graph = DGraph(data)
    train = graph.slice_time(0, start).materialize()
    model = EdgeBankPredictor(
        train.edge_src,
        train.edge_dst,
        train.edge_time,
        N=3,
        memory_mode=mode,
        window_ratio=0.5,
    )
    loader = DGDataLoader(graph.slice_time(start, 6), batch_unit='s', on_empty=None)
    evaluator = TGRABEvaluator('cause-effect', 3, undirected=False)
    scores = edgebank.eval_split(loader, model, evaluator, 3, eval_start_time=5)
    assert scores['f1'] == expected


def test_inductive_flag_requires_cause_effect(monkeypatch, capsys):
    monkeypatch.setattr(sys, 'argv', ['edgebank.py', '--inductive'])
    with pytest.raises(SystemExit) as error:
        edgebank.main()
    assert error.value.code == 2
    assert (
        '--inductive requires a tgrab-cause-effect dataset' in capsys.readouterr().err
    )
