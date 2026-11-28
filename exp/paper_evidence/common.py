"""Small CPU-only evidence contracts and atomic records."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'runs/paper_evidence_r3/s1'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(chunk)
    return h.hexdigest()


def same_tasks(tasks):
    rows = [t for t in tasks if not t['is_cross']]
    assert len(tasks) == 750 and len({t['task_id'] for t in tasks}) == 750
    assert len(rows) == 150 and len({t['source_stem'] for t in rows}) == 150
    assert all(t['source_style_id'] == t['target_style_id'] for t in rows)
    return rows


def rgb01(tensor):
    import torch
    if tensor.dtype == torch.uint8:
        return tensor.float() / 255
    if not tensor.is_floating_point() or not torch.isfinite(tensor).all():
        raise ValueError('Finite RGB01 or uint8 required')
    if tensor.min() < 0 or tensor.max() > 1:
        raise ValueError('RGB float outside [0,1]')
    return tensor.float()
