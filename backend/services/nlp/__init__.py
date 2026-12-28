"""Modular Ollama NLP pipeline.

The modules are loaded together so each stage can reuse the same helper/configuration
namespace. Public and private symbols are exported to preserve the original service API.
"""
from . import core, document_processing, job_analysis, cv_parsing
from . import cv_extraction, evidence, assessment, scoring, bias

_modules = (
    core,
    document_processing,
    job_analysis,
    cv_parsing,
    cv_extraction,
    evidence,
    assessment,
    scoring,
    bias,
)

_shared = {}
for _module in _modules:
    _shared.update({
        name: value
        for name, value in vars(_module).items()
        if not name.startswith("__")
    })

for _module in _modules:
    vars(_module).update(_shared)

globals().update(_shared)
__all__ = [name for name in _shared if not name.startswith("__")]
