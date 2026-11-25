"""The high-symmetry PASCAL3D+ dataset (CAD renders, rotations uniform over SO(3)) for training code.

The reader itself lives in pose3d.tools.high_sym.reader, which imports without image2sphere.
"""
from pose3d.tools.high_sym.reader import SPLITS, VARIANTS, HighSymPascal

__all__ = ["HighSymPascal", "SPLITS", "VARIANTS"]
