"""FastAPI application entry point."""
import logging
import re
import time
import uuid

from fastapi import FastAPI

from database import Base, engine
import models  # noqa: F401 - registers SQLAlchemy models before create_all
from routers import jobs, leaderboard, resumes
from services.nlp_service import (
    reset_processing_request_id,
    set_processing_request_id,
    test_ollama_generation,
)

Base.metadata.create_all(bind=engine)

app = FastAPI(
    title="Resume-Job Compatibility Scoring and Bias Evaluation API",
    version="3.0",
)
logger = logging.getLogger(__name__)

app.include_router(jobs.router)
app.include_router(resumes.router)
app.include_router(leaderboard.router)


@app.middleware("http")
async def trace_resume_upload_requests(request, call_next):
    """Attach a request ID to upload logs and report total request duration."""
    is_upload = (
        request.method == "POST"
        and re.fullmatch(r"/jobs/\d+/upload-cv/", request.url.path) is not None
    )
    if not is_upload:
        return await call_next(request)

    request_id = uuid.uuid4().hex[:10]
    token = set_processing_request_id(request_id)
    started = time.perf_counter()
    logger.info(
        "[UPLOAD TRACE][%s] Request received: %s %s",
        request_id,
        request.method,
        request.url.path,
    )
    try:
        response = await call_next(request)
        elapsed = time.perf_counter() - started
        logger.info(
            "[UPLOAD TRACE][%s] Response completed: HTTP %s after %.1f seconds.",
            request_id,
            response.status_code,
            elapsed,
        )
        return response
    except Exception:
        logger.exception("[UPLOAD TRACE][%s] Request failed.", request_id)
        raise
    finally:
        reset_processing_request_id(token)


@app.get("/health/")
def health_check():
    return {
        "status": "ok",
        "message": "API is running. Ollama is checked when NLP processing is requested.",
    }


@app.get("/diagnostics/ollama-generation/")
def ollama_generation_diagnostic():
    """Run a small local-model test and report its response time."""
    return test_ollama_generation(timeout_seconds=120.0)
