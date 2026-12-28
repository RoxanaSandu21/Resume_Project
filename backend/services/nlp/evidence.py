"""Backward-compatible facade for CV evidence and retrieval modules."""
from . import cv_evidence, support_rules, semantic_retrieval

_modules = (cv_evidence, support_rules, semantic_retrieval)
for _module in _modules:
    globals().update({
        name: value
        for name, value in vars(_module).items()
        if not name.startswith("__")
    })

__all__ = [name for name in globals() if not name.startswith("__")]
