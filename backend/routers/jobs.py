"""Job-posting management endpoints."""
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from database import get_db
import models
import schemas

router = APIRouter(tags=["jobs"])


@router.post("/jobs/", response_model=schemas.JobResponse)
def create_job(job: schemas.JobCreate, db: Session = Depends(get_db)):
    if not job.title.strip() or not job.description.strip():
        raise HTTPException(
            status_code=422,
            detail="Job title and description are required.",
        )

    db_job = models.Job(
        title=job.title.strip(),
        description=job.description.strip(),
    )
    db.add(db_job)
    db.commit()
    db.refresh(db_job)
    return db_job


@router.get("/jobs/", response_model=list[schemas.JobResponse])
def get_jobs(db: Session = Depends(get_db)):
    return db.query(models.Job).order_by(models.Job.id.desc()).all()


@router.delete("/jobs/{job_id}/")
def delete_job(job_id: int, db: Session = Depends(get_db)):
    job = db.query(models.Job).filter(models.Job.id == job_id).first()
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")

    # Candidates can have evaluations for multiple jobs, so deleting one job
    # must not remove the shared candidate records or their uploaded CVs.
    db.query(models.Evaluation).filter(
        models.Evaluation.job_id == job_id
    ).delete(synchronize_session=False)
    db.delete(job)
    db.commit()
    return {"message": "Job posting and its evaluations were deleted."}
