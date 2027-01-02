"""Keep historical exports available without loading optional backends on graph imports."""

__all__ = [
    "ModularClusterNet", "HAS_TORCH", "AlgebraicClusterModel", "GraphClusterModel",
    "AlgebraicClusterLearner", "ACANPredictor",
]


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import acan
    value = getattr(acan, name)
    globals()[name] = value
    return value
