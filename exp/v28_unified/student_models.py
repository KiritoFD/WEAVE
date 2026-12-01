"""Compatibility path; student models live in src.model."""
from src.model.blocks import SpatialRoutedResBlock
from src.model.e_core import UnifiedHybridUNet, BridgeHybridUNet
from src.model.student import PixelBridgeV28, UnifiedUnleashedUNet, build_student_model
__all__ = ['SpatialRoutedResBlock', 'UnifiedHybridUNet', 'BridgeHybridUNet', 'PixelBridgeV28', 'UnifiedUnleashedUNet', 'build_student_model']
