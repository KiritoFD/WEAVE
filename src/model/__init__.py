"""CLEAVE models plus checkpoint-compatible historical model imports."""
from importlib import import_module
import sys

for _name in ("canon", "critic", "unet", "transport", "edit_adapter"):
    _module = import_module(f"{__name__}.legacy.{_name}")
    sys.modules[f"{__name__}.{_name}"] = _module

from .legacy.unet import C3UNet, ConditionalScoreNet
from .legacy.critic import LatentStyleNet
from .legacy.canon import ContentCanonicalizer, canonicalizer
from .legacy.transport import SingleStepTransportNet
from .legacy.edit_adapter import EditResidualAdapter
from .prism import LatentStyleFiberStem, PRISMFlashNet, SelfAttentiveLatentLayoutStem

__all__ = ["C3UNet", "ConditionalScoreNet", "LatentStyleNet", "ContentCanonicalizer",
           "canonicalizer", "SingleStepTransportNet", "EditResidualAdapter",
           "LatentStyleFiberStem", "PRISMFlashNet", "SelfAttentiveLatentLayoutStem"]
