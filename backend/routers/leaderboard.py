"""Candidate leaderboard and deletion endpoints."""
import logging
import os
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from database import get_db
import models
from settings import BACKEND_DIR, UPLOAD_DIR

router = APIRouter(tags=["candidates"])
logger = logging.getLogger(__name__)


@router.get("/jobs/{job_id}/leaderboard/")
def get_leaderboard(job_id: int, db: Session = Depends(get_db)):
    job = db.query(models.Job).filter(models.Job.id == job_id).first()
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")

    evaluations = (
        db.query(models.Evaluation, models.Candidate)
        .join(models.Candidate, models.Evaluation.candidate_id == models.Candidate.id)
        .filter(models.Evaluation.job_id == job_id)
        .order_by(models.Evaluation.match_score.desc())
        .all()
    )

    return [
        {
            "candidate_id": candidate.id,
            "full_name": candidate.full_name,
            "email": candidate.email,
            "phone": candidate.phone,
            "match_score": evaluation.match_score,
            "bias_report": evaluation.bias_report,
            "submitted_at": evaluation.created_at,
        }
        for evaluation, candidate in evaluations
    ]


@router.delete("/candidates/{candidate_id}/")
def delete_candidate(candidate_id: int, db: Session = Depends(get_db)):
    candidate = (
        db.query(models.Candidate)
        .filter(models.Candidate.id == candidate_id)
        .first()
    )
    if not candidate:
        raise HTTPException(status_code=404, detail="Candidate not found.")

    stored_path = candidate.file_path
    db.query(models.Evaluation).filter(
        models.Evaluation.candidate_id == candidate_id
    ).delete(synchronize_session=False)
    db.delete(candidate)
    db.commit()

    # Only delete files that resolve inside this application's upload directory.
    if stored_path:
        normalized_path = str(stored_path).replace("\\", os.sep)
        candidate_file = Path(normalized_path)
        if not candidate_file.is_absolute():
            candidate_file = BACKEND_DIR / candidate_file
        candidate_file = candidate_file.resolve()

        if candidate_file.is_file() and candidate_file.parent == UPLOAD_DIR.resolve():
            try:
                candidate_file.unlink()
            except OSError:
                logger.warning(
                    "Candidate %s was deleted, but its file could not be removed.",
                    candidate_id,
                )

    return {"message": "Candidate and all associated evaluations were deleted."}
