import torch

from autohdr.models.lut import apply_lut, identity_lut


def test_lut_identity():
    torch.manual_seed(0)
    x = torch.rand(2, 3, 16, 16)
    lut = identity_lut(33)
    out = apply_lut(x, lut)
    assert torch.max(torch.abs(out - x)) < 2e-4



