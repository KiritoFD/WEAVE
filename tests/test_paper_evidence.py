import pytest
import torch
from exp.paper_evidence.common import ROOT, read, same_tasks, rgb01


def test_same_task_contract():
    tasks=read(ROOT/'eval_protocol/tasks_750.json')['tasks']
    assert len(same_tasks(tasks))==150
    with pytest.raises(AssertionError): same_tasks(tasks[:-1]+[tasks[0]])


def test_rgb_ranges():
    assert torch.equal(rgb01(torch.tensor([0,255],dtype=torch.uint8)),torch.tensor([0.,1.]))
    with pytest.raises(ValueError): rgb01(torch.tensor([128.]))
    with pytest.raises(ValueError): rgb01(torch.tensor([float('nan')]))
