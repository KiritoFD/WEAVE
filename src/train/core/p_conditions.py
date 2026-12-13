"""P training condition controls shared by formal, burn and shadow streams."""
from __future__ import annotations

from pathlib import Path
import torch


def sample_train_tau(count: int, mode: str, *, device="cpu", generator=None,
                     high_fraction: float = .8) -> torch.Tensor:
    def draw():
        return torch.rand(count, device=device, generator=generator)
    if mode == "uniform":
        return draw()
    if mode == "high80":
        high = draw() < float(high_fraction)
        return torch.where(high, .30 + .70 * draw(), .30 * draw())
    if mode == "high_tail20":
        return torch.where(draw() < .20, .75 + .25 * draw(), draw())
    raise ValueError(f"unsupported P time sampling mode: {mode}")


def load_pool_conditions(path: Path, fraction: float, *, batch_size: int,
                         z: torch.Tensor, y16: torch.Tensor, q16: torch.Tensor,
                         q32_hi: torch.Tensor | None, y_mode: str, w_luma: torch.Tensor,
                         b_luma: torch.Tensor, coarse_y, project_y, device="cpu"):
    """No-Pool is explicit and never touches the optional Pool C file."""
    if not 0 <= float(fraction) <= 1:
        raise ValueError("pool_c_fraction must be in [0,1]")
    n_pool = round(batch_size * float(fraction))
    if not n_pool:
        empty = torch.empty(0, dtype=torch.long, device=device)
        return (None, y16[:0], z[:0], y16[:0] if y_mode == "real" else None,
                empty, empty, q16[:0], q32_hi[:0] if q32_hi is not None else None)
    pool = torch.load(path, map_location="cpu", weights_only=False)
    if "schema_version" in pool:
        if pool["schema_version"] != 1:
            raise ValueError(f"unsupported Pool C schema version: {pool['schema_version']}")
        py = pool["y16"]
        pz = pool["z_real"]
        if (py.shape[1:] != (1, 16, 16) or py.dtype != torch.float16
                or pz.shape[1:] != (4, 64, 64) or pz.dtype != torch.float16
                or pool["real_idx"].dtype != torch.int64 or pool["tid"].dtype != torch.int64):
            raise ValueError("Pool C schema v1 tensors differ from P11 contract")
    else:
        py = coarse_y(pool["y_64"].float()).half()
        pz = pool["z_real"]
    tid, ridx = pool["tid"].long(), pool["real_idx"].long()
    if not len(tid) or len(tid) != len(ridx) or bool(((ridx < 0) | (ridx >= len(z))).any()):
        raise ValueError("Pool C indices/rows are invalid")
    py_real = (project_y(pz.float(), w_luma.cpu().float(), b_luma.cpu().float()).half()
               if y_mode == "real" else None)
    index = ridx.to(q16.device)
    return pool, py, pz, py_real, tid.to(device), ridx.to(device), q16[index], q32_hi[index] if q32_hi is not None else None


def load_synthetic_q32(path: Path, pool: dict, q16_template: torch.Tensor,
                        pool_path: Path) -> tuple[torch.Tensor, str]:
    """Saved-W CNX Q32 only; historical Pool C q_32 is a different feature space."""
    cache = torch.load(path, map_location="cpu", weights_only=False)
    for key in ("q32", "real_idx", "tid", "pool_sha256", "basis_sha256", "preprocessing"):
        if key not in cache:
            raise ValueError(f"synthetic Q32 cache missing {key}")
    q32 = cache["q32"]
    if q32.shape != q16_template.shape or not torch.isfinite(q32).all():
        raise ValueError("synthetic Q32 shape/nonfinite mismatch")
    if not torch.equal(cache["real_idx"].long(), pool["real_idx"].long()) or not torch.equal(cache["tid"].long(), pool["tid"].long()):
        raise ValueError("synthetic Q32 Pool C identity/order mismatch")
    from src.train.core.checkpoint import sha256_file
    if cache["pool_sha256"] != sha256_file(pool_path):
        raise ValueError("synthetic Q32 Pool C byte hash mismatch")
    if not isinstance(cache["preprocessing"], dict) or not cache["basis_sha256"]:
        raise ValueError("synthetic Q32 provenance incomplete")
    return q32.cpu(), sha256_file(path)


def replace_synthetic_q32(real: torch.Tensor, synthetic: torch.Tensor | None,
                          fraction: float, *, generator=None) -> torch.Tensor:
    if not 0 <= float(fraction) <= 1:
        raise ValueError("pool_synthetic_q_fraction must be in [0,1]")
    if synthetic is None or fraction == 0 or len(real) == 0:
        return real
    if real.shape != synthetic.shape:
        raise ValueError("synthetic/real Q32 shapes differ")
    mask = torch.rand(len(real), generator=generator).to(real.device) < float(fraction)
    return torch.where(mask[:, None, None, None], synthetic.to(real.device), real)


def rotating_group_mask(target_style: torch.Tensor, is_pool: torch.Tensor, step: int) -> torch.Tensor:
    """Visit {style0,style1,style2}, then {style3,style4,PoolC}."""
    group = torch.where(is_pool.bool(), torch.full_like(target_style, 5), target_style.long())
    start = 0 if int(step) % 2 else 3
    return (group >= start) & (group < start + 3)
