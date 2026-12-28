"""Backward-compatible entry point for the modular Ollama NLP pipeline.

Existing API routes and scripts can continue importing from services.nlp_service.
Implementation is organized under services.nlp/.
"""
from .nlp import *  # noqa: F401,F403
