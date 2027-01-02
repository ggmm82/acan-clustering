"""
ACAN 15: Algebraic Concept Attention Network
==============================================

Unified white-box concept discovery on heterogeneous relational tables and
causal tabular text modeling through a single ``ConceptModel`` engine.
"""

__version__ = "15.0.0"
__all__ = [
    "ConceptModel",
    "ModularClusterNet",
    "AlgebraicClusterModel",
    "GraphClusterModel",
    "AlgebraicClusterLearner",
    "ACANPredictor",
    "HAS_TORCH",
]

_LAZY = {
    "ConceptModel": (".core.concepts", "ConceptModel"),
    "ModularClusterNet": (".core.network", "ModularClusterNet"),
    "HAS_TORCH": (".core.network", "HAS_TORCH"),
    "AlgebraicClusterModel": (".core.model", "AlgebraicClusterModel"),
    "GraphClusterModel": (".core.model", "GraphClusterModel"),
    "AlgebraicClusterLearner": (".core.learner", "AlgebraicClusterLearner"),
    "ACANPredictor": (".core.learner", "ACANPredictor"),
}


def __getattr__(name):
    target = _LAZY.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module
    module = import_module(target[0], __name__)
    value = getattr(module, target[1])
    globals()[name] = value
    return value
