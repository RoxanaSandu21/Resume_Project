"""NLP service for Resume-Job Compatibility Scoring and Bias Evaluation.

Requirements:
- Ollama running locally with qwen2.5:7b-instruct pulled
- pip packages from requirements.txt

The skill/requirement vocabulary is not hardcoded. A local LLM extracts structured
requirements and CV evidence; embeddings retrieve potentially relevant evidence;
the LLM judges those evidence/requirement pairs. Final aggregation is deterministic.
"""

from __future__ import annotations

import copy
import logging
import os
import re
import time
from contextvars import ContextVar
from functools import lru_cache
from typing import Literal

import fitz  # PyMuPDF
import numpy as np
from ollama import Client
from pydantic import BaseModel, Field, ValidationError
from sentence_transformers import SentenceTransformer

OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b-instruct")
OLLAMA_TIMEOUT_SECONDS = float(os.getenv("OLLAMA_TIMEOUT_SECONDS", "900"))
# Keep the local model resident between processing stages and repeated uploads.
# This affects model loading only; it does not change generation settings or scoring.
OLLAMA_KEEP_ALIVE = os.getenv("OLLAMA_KEEP_ALIVE", "30m")
_ollama_client = Client(timeout=OLLAMA_TIMEOUT_SECONDS)
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
)
MAX_JOB_CHARS = 18000
MAX_CV_CHARS = 26000
TOP_EVIDENCE_PER_REQUIREMENT = 5

# These are scoring/configuration values, not a hardcoded list of skills.
PRIORITY_WEIGHTS = {
    "required": 3.0,
    # A preferred criterion is optional, so it carries half the weight of a required one.
    "preferred": 1.5,
    "nice_to_have": 1.0,
    "unspecified": 1.5,
}
# A permissive retrieval threshold: embeddings retrieve candidates, but never decide the match.
RETRIEVAL_MIN_SIMILARITY = 0.10

_embedding_model: SentenceTransformer | None = None
logger = logging.getLogger(__name__)
_CURRENT_REQUEST_ID: ContextVar[str] = ContextVar("resume_processing_request_id", default="standalone")


def set_processing_request_id(request_id: str):
    """Attach an upload request ID to NLP logs for this request context."""
    return _CURRENT_REQUEST_ID.set(request_id)


def reset_processing_request_id(token) -> None:
    """Restore the previous NLP request context."""
    _CURRENT_REQUEST_ID.reset(token)


# ---------- Structured output schemas for Ollama ----------

class JobRequirement(BaseModel):
    text: str = Field(description="Concise, independently assessable job requirement")
    category: Literal[
        "technical_skill",
        "domain_knowledge",
        "experience",
        "education",
        "certification",
        "language",
        "responsibility",
        "other",
    ]
    priority: Literal["required", "preferred", "nice_to_have", "unspecified"]
    source_text: str = Field(description="An exact quote copied from the source job description")


class JobExtraction(BaseModel):
    job_title: str
    summary: str
    requirements: list[JobRequirement] = Field(default_factory=list)


class CVSkill(BaseModel):
    name: str
    category: Literal["technical_skill", "domain_knowledge", "soft_skill", "tool", "language", "other"]
    evidence: str = Field(description="An exact quote copied from the CV")


class CVExperience(BaseModel):
    role: str
    organization: str
    dates: str
    responsibilities: list[str] = Field(
        default_factory=list,
        description="Verbatim duties, tasks, and achievements belonging to this role",
    )
    evidence: str = Field(description="An exact quote copied from the CV")


class CVEducation(BaseModel):
    qualification: str
    institution: str
    dates: str
    evidence: str = Field(description="An exact quote copied from the CV")


class CVProject(BaseModel):
    name: str
    description: list[str] = Field(default_factory=list)
    technologies: list[str] = Field(default_factory=list)
    evidence: str = Field(description="An exact project excerpt copied from the CV")


class CVCertification(BaseModel):
    name: str
    issuer: str
    date: str
    evidence: str = Field(description="An exact quote copied from the CV")


class CVExtraction(BaseModel):
    full_name: str
    summary: str
    skills: list[CVSkill] = Field(default_factory=list)
    experience: list[CVExperience] = Field(default_factory=list)
    education: list[CVEducation] = Field(default_factory=list)
    projects: list[CVProject] = Field(default_factory=list)
    certifications: list[CVCertification] = Field(default_factory=list)
    languages: list[CVSkill] = Field(default_factory=list)


class RequirementAssessment(BaseModel):
    requirement_index: int
    status: Literal["matched", "partial", "missing"]
    score: int = Field(ge=0, le=100)
    evidence_ids: list[str] = Field(default_factory=list)
    explanation: str


class MatchAssessmentOutput(BaseModel):
    assessments: list[RequirementAssessment] = Field(default_factory=list)


# ---------- General helpers ----------


def _get_embedding_model() -> SentenceTransformer:
    """Load and cache the embedding model, logging the initial load duration."""
    global _embedding_model
    if _embedding_model is None:
        started = time.perf_counter()
        print(f"[NLP] Loading embedding model '{EMBEDDING_MODEL}'. The first download/load can take a while.", flush=True)
        logger.info("[NLP] Loading embedding model '%s'. The first download/load can take a while.", EMBEDDING_MODEL)
        try:
            _embedding_model = SentenceTransformer(EMBEDDING_MODEL)
        except Exception:
            logger.exception("[NLP] Failed to load embedding model '%s'.", EMBEDDING_MODEL)
            raise
        elapsed = time.perf_counter() - started
        print(f"[NLP] Embedding model loaded in {elapsed:.1f} seconds.", flush=True)
        logger.info(
            "[NLP] Embedding model loaded in %.1f seconds.",
            elapsed,
        )
    return _embedding_model


def _compact_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _normalized_for_grounding(text: str) -> str:
    """Normalize punctuation/whitespace so extracted quotes can be checked."""
    text = text.casefold()
    text = re.sub(r"[^\w]+", " ", text, flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip()


def _quote_is_in_source(quote: str, source: str) -> bool:
    quote_normalized = _normalized_for_grounding(quote)
    source_normalized = _normalized_for_grounding(source)
    return bool(quote_normalized) and quote_normalized in source_normalized


def _ollama_extract(schema: type[BaseModel], system_prompt: str, user_prompt: str) -> BaseModel:
    """Call Ollama with task-specific output limits and log request-level performance."""
    request_id = _CURRENT_REQUEST_ID.get()
    schema_name = schema.__name__
    # CV extraction returns the largest structured payload; allow enough output for complete JSON.
    default_limits = {
        "CVExtraction": 4096,
        "JobExtraction": 2048,
        "MatchAssessmentOutput": 1024,
    }
    env_names = {
        "CVExtraction": "OLLAMA_MAX_PREDICT_CV",
        "JobExtraction": "OLLAMA_MAX_PREDICT_JOB",
        "MatchAssessmentOutput": "OLLAMA_MAX_PREDICT_MATCH",
    }
    default_limit = default_limits.get(schema_name, 1024)
    env_name = env_names.get(schema_name)
    try:
        max_output_tokens = max(
            128,
            int(os.getenv(env_name, str(default_limit))) if env_name else default_limit,
        )
    except ValueError:
        logger.warning(
            "[NLP][%s] Invalid %s value; using %s output tokens.",
            request_id,
            env_name,
            default_limit,
        )
        max_output_tokens = default_limit

    started = time.perf_counter()
    print(
        f"[NLP][{request_id}] Starting Ollama task '{schema_name}' using model "
        f"'{OLLAMA_MODEL}' (input: {len(user_prompt)} characters; "
        f"output limit: {max_output_tokens} tokens).",
        flush=True,
    )
    logger.info(
        "[NLP][%s] Starting Ollama task '%s' using model '%s' "
        "(input: %s characters; output limit: %s tokens).",
        request_id,
        schema_name,
        OLLAMA_MODEL,
        len(user_prompt),
        max_output_tokens,
    )
    try:
        response = _ollama_client.chat(
            model=OLLAMA_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            format=schema.model_json_schema(),
            options={"temperature": 0, "num_predict": max_output_tokens},
            keep_alive=OLLAMA_KEEP_ALIVE,
        )
        elapsed = time.perf_counter() - started
        generated_tokens = getattr(response, "eval_count", None)
        generation_duration_ns = getattr(response, "eval_duration", None)
        generation_speed = None
        if generated_tokens and generation_duration_ns:
            generation_speed = generated_tokens / (generation_duration_ns / 1_000_000_000)

        prompt_tokens = getattr(response, "prompt_eval_count", None)
        prompt_duration_ns = getattr(response, "prompt_eval_duration", None)
        prompt_speed = None
        if prompt_tokens and prompt_duration_ns:
            prompt_speed = prompt_tokens / (prompt_duration_ns / 1_000_000_000)
        model_load_ns = getattr(response, "load_duration", None)
        done_reason = getattr(response, "done_reason", None)

        metrics = []
        if model_load_ns is not None:
            metrics.append(f"model_load_seconds={model_load_ns / 1_000_000_000:.2f}")
        if prompt_tokens is not None:
            metrics.append(f"prompt_tokens={prompt_tokens}")
        if prompt_duration_ns is not None:
            metrics.append(f"prompt_eval_seconds={prompt_duration_ns / 1_000_000_000:.2f}")
        if prompt_speed is not None:
            metrics.append(f"prompt_tokens_per_second={prompt_speed:.2f}")
        if generated_tokens is not None:
            metrics.append(f"output_tokens={generated_tokens}")
        if generation_duration_ns is not None:
            metrics.append(f"generation_seconds={generation_duration_ns / 1_000_000_000:.2f}")
        if generation_speed is not None:
            metrics.append(f"generation_tokens_per_second={generation_speed:.2f}")
        if done_reason:
            metrics.append(f"done_reason={done_reason}")
        metrics_text = "; " + ", ".join(metrics) if metrics else ""
        print(
            f"[NLP][{request_id}] Ollama generation completed for '{schema_name}' "
            f"in {elapsed:.1f} seconds{metrics_text}.",
            flush=True,
        )
        logger.info(
            "[NLP][%s] Ollama generation completed for '%s' in %.1f seconds%s.",
            request_id,
            schema_name,
            elapsed,
            metrics_text,
        )
        # Parse only after recording generation metrics so invalid/truncated JSON
        # still leaves prompt, generation, and stop-reason diagnostics in the log.
        parsed = schema.model_validate_json(response.message.content)
        return parsed
    except Exception as exc:
        elapsed = time.perf_counter() - started
        print(
            f"[NLP][{request_id}] FAILED Ollama task '{schema_name}' after "
            f"{elapsed:.1f} seconds: {type(exc).__name__}: {exc}",
            flush=True,
        )
        logger.exception(
            "[NLP][%s] Ollama task '%s' failed after %.1f seconds.",
            request_id,
            schema_name,
            elapsed,
        )
        if isinstance(exc, ValidationError):
            message = (
                f"Ollama returned incomplete or invalid structured JSON for {schema_name}. "
                "The model may have stopped before completing the requested schema. "
                f"Technical details: {exc}"
            )
        else:
            message = (
                "Could not use the local Ollama model. Check that Ollama is installed and running, "
                f"and that the model '{OLLAMA_MODEL}' has been downloaded. Technical details: {exc}"
            )
        raise RuntimeError(message) from exc


def test_ollama_generation(timeout_seconds: float = 120.0) -> dict:
    """Run a tiny generation request to measure whether the local model responds."""
    started = time.perf_counter()
    logger.info("[NLP] Running Ollama generation diagnostic with a %.0f-second timeout.", timeout_seconds)
    try:
        diagnostic_client = Client(timeout=timeout_seconds)
        response = diagnostic_client.chat(
            model=OLLAMA_MODEL,
            messages=[
                {"role": "user", "content": "Reply with exactly the word READY."}
            ],
            options={"temperature": 0, "num_predict": 8},
        )
        elapsed = round(time.perf_counter() - started, 2)
        answer = (response.message.content or "").strip()
        logger.info("[NLP] Ollama generation diagnostic completed in %.2f seconds.", elapsed)
        return {
            "status": "ok",
            "model": OLLAMA_MODEL,
            "elapsed_seconds": elapsed,
            "response": answer,
            "message": "Ollama successfully generated a response.",
        }
    except Exception as exc:
        elapsed = round(time.perf_counter() - started, 2)
        logger.exception("[NLP] Ollama generation diagnostic failed after %.2f seconds.", elapsed)
        return {
            "status": "error",
            "model": OLLAMA_MODEL,
            "elapsed_seconds": elapsed,
            "message": (
                f"Ollama did not complete a test generation within the diagnostic request. "
                f"Check that Ollama is running and the model '{OLLAMA_MODEL}' is installed. "
                f"Technical details: {exc}"
            ),
        }



# Export private helpers as well so the modular facade remains backwards compatible.
__all__ = [name for name in globals() if not name.startswith("__")]
