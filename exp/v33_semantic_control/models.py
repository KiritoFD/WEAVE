"""Compatibility path; canonical model components live in src.model.conditioning."""
from src.model.conditioning import (
    ConvNeXtMultiScaleExtractor, PCoreWithSemanticControl, SemanticControlAdapter, integrate_v33_trajectory, Q64ResidualAdapter, PCoreWithQ64Adapter, extract_cnx_q32_hi, partial_whitening_residual, stiefel_q64_plus, _orthonormal_complement_rows
)
__all__ = ['ConvNeXtMultiScaleExtractor', 'PCoreWithSemanticControl', 'SemanticControlAdapter', 'integrate_v33_trajectory', 'Q64ResidualAdapter', 'PCoreWithQ64Adapter', 'extract_cnx_q32_hi', 'partial_whitening_residual', 'stiefel_q64_plus']
