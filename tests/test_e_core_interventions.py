"""The E inference switches preserve the frozen production model by default."""
import torch

from src.model.blocks import SpatialRoutedResBlock
from src.model.e_core import UnifiedHybridUNet


def test_default_e_core_topology_and_state_dict_match_explicit_production_contract():
    torch.manual_seed(26)
    implicit = UnifiedHybridUNet(stats_dim=8, w0=32, w1=48, w2=64, cond_dim=64)
    torch.manual_seed(26)
    explicit = UnifiedHybridUNet(
        stats_dim=8, w0=32, w1=48, w2=64, cond_dim=64,
        source_gate_mode="release", spatial_route=True, chroma_scale=.35, noise_scale=.12,
    )
    torch.manual_seed(26)
    no_route = UnifiedHybridUNet(
        stats_dim=8, w0=32, w1=48, w2=64, cond_dim=64, spatial_route=False,
    )
    assert tuple(implicit.state_dict()) == tuple(explicit.state_dict())
    assert all(torch.equal(implicit.state_dict()[key], explicit.state_dict()[key])
               for key in implicit.state_dict())
    assert tuple(implicit.state_dict()) == tuple(no_route.state_dict())
    assert all(torch.equal(implicit.state_dict()[key], no_route.state_dict()[key])
               for key in implicit.state_dict())
    assert all(implicit.dec32[index].__class__ is explicit.dec32[index].__class__
               for index in range(2))
    assert all(implicit.dec64[index].__class__ is explicit.dec64[index].__class__
               for index in range(2))


def test_spatial_routed_block_default_is_exactly_the_production_route():
    block = SpatialRoutedResBlock(width=32, cond_dim=64, route_ch=24).eval()
    x, cond, route = torch.randn(2, 32, 16, 16), torch.randn(2, 64), torch.randn(2, 24, 16, 16)
    with torch.inference_mode():
        default = block(x, cond, route)
        explicit = block(x, cond, route, route_enabled=True)
    assert torch.equal(default, explicit)
