import pytest
import torch
from exp.paper_evidence.common import ROOT, read, same_tasks, rgb01
from exp.paper_evidence.matched_one import input_contract
from exp.paper_evidence.scoring import _cluster_ci, _paired


def test_same_task_contract():
    tasks=read(ROOT/'eval_protocol/tasks_750.json')['tasks']
    assert len(same_tasks(tasks))==150
    with pytest.raises(AssertionError): same_tasks(tasks[:-1]+[tasks[0]])


def test_rgb_ranges():
    assert torch.equal(rgb01(torch.tensor([0,255],dtype=torch.uint8)),torch.tensor([0.,1.]))
    with pytest.raises(ValueError): rgb01(torch.tensor([128.]))
    with pytest.raises(ValueError): rgb01(torch.tensor([float('nan')]))


def test_matched_reference_contract_is_canonical_same150():
    tasks, manifest, refs = input_contract(validate_paths=False)
    assert len(tasks) == len(manifest) == 150
    assert len(refs) == 5
    assert set(manifest) == {t['task_id'] for t in tasks}
    for style in refs:
        assert sum(t['target_style'] == style for t in tasks) == 30


def test_full_matched_reference_contract_keeps_canonical_task_order():
    from exp.paper_evidence.matched_one import input_contract
    tasks, manifest, refs = input_contract(validate_paths=False, full_test750=True)
    assert len(tasks) == len(manifest) == 750
    assert len(refs) == 5
    assert sum(t['is_cross'] for t in tasks) == 600
    assert sum(not t['is_cross'] for t in tasks) == 150
    assert [t['task_id'] for t in tasks] == [t['task_id'] for t in read(ROOT/'eval_protocol/tasks_750.json')['tasks']]


def test_cluster_bootstrap_and_paired_join_use_task_ids():
    a = [dict(task_id=f's/{i}/x', src_stem=f's/{i}', value=float(i)) for i in range(3)]
    b = [dict(task_id=f's/{i}/x', src_stem=f's/{i}', value=float(i)-1) for i in reversed(range(3))]
    ci = _cluster_ci([r['value'] for r in a], [r['src_stem'] for r in a], n_boot=100, seed=7)
    paired = _paired(a,b,'value')
    assert ci['mean'] == 1.0
    assert paired['n'] == 3
    assert paired['delta_a_minus_b']['mean'] == 1.0
