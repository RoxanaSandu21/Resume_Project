"""Backward-compatible facade for CV section parsers."""
from . import cv_skills, cv_experience, cv_projects, cv_education

_modules = (cv_skills, cv_experience, cv_projects, cv_education)
for _module in _modules:
    globals().update({
        name: value
        for name, value in vars(_module).items()
        if not name.startswith("__")
    })

__all__ = [name for name in globals() if not name.startswith("__")]
