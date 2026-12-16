"""Apply the package's e3nn compatibility setting before test collection."""
import torch

# Some tests import e3nn before pxd_epc. Its legacy spherical-harmonic
# constants contain built-in slices. Keep PyTorch's weights-only loader.
if hasattr(torch.serialization, "add_safe_globals"):
    torch.serialization.add_safe_globals([slice])
