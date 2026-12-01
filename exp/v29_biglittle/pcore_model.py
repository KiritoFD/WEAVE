"""Compatibility path; canonical architecture lives in src.model.p_core."""
from src.model.p_core import PCoreSLFUNet, match_raw_k8_submode
__all__ = ["PCoreSLFUNet", "match_raw_k8_submode"]
