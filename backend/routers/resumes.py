"""Resume upload, extraction, scoring, and persistence endpoint."""
import logging
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from sqlalchemy.orm import Session

from database import get_db
import models
from settings import MAX_UPLOAD_BYTES, UPLOAD_DIR
from services.nlp_service import (
    calculate_hybrid_match_score,
    evaluate_bias,
    extract_candidate_info,
    extract_cv_information,
    extract_text_from_pdf,
)

router = APIRouter(tags=["resumes"])
logger = logging.getLogger(__name__)


def _remove_uploaded_file(file_path: Path) -> None:
    try:
        if file_path.is_file() and file_path.parent.resolve() == UPLOAD_DIR.resolve():
            file_path.unlink()
    except OSError:
        logger.warning("Could not remove temporary resume file: %s", file_path)


@router.post("/jobs/{job_id}/upload-cv/")
def upload_cv(
    job_id: int,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    job = db.query(models.Job).filter(models.Job.id == job_id).first()
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")

    original_filename = file.filename or "resume.pdf"
    if Path(original_filename).suffix.lower() != ".pdf":
        raise HTTPException(status_code=415, detail="Only PDF CV files are accepted.")

    content = file.file.read(MAX_UPLOAD_BYTES + 1)
    if not content:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"PDF is too large. Maximum allowed size is {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
        )

    file_path = UPLOAD_DIR / f"{uuid.uuid4().hex}.pdf"
    file_path.write_bytes(content)
    logger.info(
        "Stored uploaded resume (%s bytes) for job_id=%s.",
        len(content),
        job_id,
    )

    try:
        logger.info("Stage 1/5: extracting PDF text.")
        cv_text = extract_text_from_pdf(str(file_path))

        logger.info("Stage 2/5: extracting structured CV information.")
        cv_data = extract_cv_information(cv_text)
        candidate_info = extract_candidate_info(cv_text, cv_info=cv_data)

        logger.info("Stage 3/5: extracting job requirements and assessing evidence.")
        match_result = calculate_hybrid_match_score(
            job.description,
            cv_text,
            job_title=job.title,
            cv_data=cv_data,
        )

        logger.info("Stage 4/5: running textual proxy-indicator screening.")
        bias_report = evaluate_bias(cv_text)

    except ValueError as exc:
        _remove_uploaded_file(file_path)
        logger.warning("Resume validation failed for job_id=%s: %s", job_id, exc)
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        _remove_uploaded_file(file_path)
        logger.exception("NLP processing failed for job_id=%s.", job_id)
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        _remove_uploaded_file(file_path)
        logger.exception("Unexpected resume-processing error for job_id=%s.", job_id)
        raise HTTPException(
            status_code=500,
            detail=f"Resume processing failed ({type(exc).__name__}). Check the backend terminal for details.",
        ) from exc

    bias_report["match_details"] = {
        "explanation": match_result["explanation"],
        "matched_skills": match_result["matched_skills"],
        "partial_requirements": match_result["partial_requirements"],
        "missing_skills": match_result["missing_skills"],
        "required_missing": match_result["required_missing"],
        "requirement_details": match_result["requirement_details"],
        "semantic_similarity": match_result["semantic_similarity"],
        "scoring_method": match_result["scoring_method"],
        "extracted_requirements_count": match_result["extracted_requirements_count"],
        "extracted_cv_skills_count": match_result["extracted_cv_skills_count"],
        "evidence_covered_count": match_result["evidence_covered_count"],
        "requirements_total_count": match_result["requirements_total_count"],
        "evidence_coverage_percent": match_result["evidence_coverage_percent"],
        "fully_matched_count": match_result["fully_matched_count"],
        "required_missing_count": match_result["required_missing_count"],
        "required_criteria_score": match_result["required_criteria_score"],
        "required_criteria_count": match_result["required_criteria_count"],
    }

    try:
        db_candidate = models.Candidate(
            full_name=candidate_info["full_name"],
            email=candidate_info["email"],
            phone=candidate_info["phone"],
            # Keep paths relative to the backend directory for portability.
            file_path=str(file_path.relative_to(UPLOAD_DIR.parent)),
            parsed_text=cv_text,
        )
        db.add(db_candidate)
        db.flush()

        db_evaluation = models.Evaluation(
            job_id=job.id,
            candidate_id=db_candidate.id,
            match_score=match_result["score"],
            bias_report=bias_report,
        )
        db.add(db_evaluation)
        db.commit()
        db.refresh(db_candidate)

    except Exception as exc:
        db.rollback()
        _remove_uploaded_file(file_path)
        logger.exception("Could not persist resume evaluation for job_id=%s.", job_id)
        raise HTTPException(
            status_code=500,
            detail="Database save failed. Check the backend terminal for details.",
        ) from exc

    logger.info(
        "Resume processing completed for candidate_id=%s with score=%.2f.",
        db_candidate.id,
        match_result["score"],
    )
    return {
        "message": "CV processed successfully.",
        "candidate_id": db_candidate.id,
        "full_name": db_candidate.full_name,
        "match_score": match_result["score"],
        "bias_report": bias_report,
        "extracted_information": {
            "skills": cv_data.get("skills", []),
            "experience": cv_data.get("experience", []),
            "education": cv_data.get("education", []),
            "projects": cv_data.get("projects", []),
            "certifications": cv_data.get("certifications", []),
            "languages": cv_data.get("languages", []),
        },
    }
