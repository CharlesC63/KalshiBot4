"""Feature library for the alpha factory.

Exposes `FeatureDef` + the `FEATURES` registry. See `library.py`.
"""

from kalshibot4.shared.alpha.features.library import FEATURES, FeatureDef, get_feature

__all__ = ["FEATURES", "FeatureDef", "get_feature"]
