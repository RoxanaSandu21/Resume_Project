# Resume-Job Compatibility Scoring and Bias Evaluation

A local research prototype built with FastAPI, Streamlit, PostgreSQL, Ollama, and Sentence Transformers.

## Project structure

```text
backend/
  main.py                  FastAPI application entry point
  routers/
    jobs.py                Job-posting management endpoints
    resumes.py             Resume upload and evaluation endpoint
    leaderboard.py         Candidate leaderboard and deletion endpoints
  services/
    nlp_service.py         Backwards-compatible NLP import facade
    nlp/
      core.py              Configuration, schemas, Ollama client, shared helpers
      document_processing.py
      job_analysis.py
      cv_skills.py
      cv_experience.py
      cv_projects.py
      cv_education.py
      cv_parsing.py          CV parser compatibility facade
      cv_extraction.py
      cv_evidence.py
      support_rules.py
      semantic_retrieval.py
      evidence.py            evidence compatibility facade
      assessment.py
      scoring.py
      bias.py
  tests/
    test_evidence_rules.py
frontend/
  app.py                   Streamlit application entry point
  api_client.py            FastAPI HTTP client
  ui/
    components.py          Metrics, evidence, bias, and extracted-CV views
    pages/
      manage_jobs.py
      evaluate_candidates.py
```

The modular NLP package preserves the existing `services.nlp_service` import path, so the API and existing callers do not need to know about the internal module layout.

## 1. Prerequisites

- Python 3.12
- PostgreSQL running locally, with a database created for this project
- Ollama installed and running
- Optional: Tesseract OCR installed and available on `PATH`. It is used only as a fallback when a project heading appears truncated in otherwise selectable PDF text; normal text extraction does not require it.
- The local model downloaded:

  ```powershell
  ollama pull qwen2.5:7b-instruct
  ```

The first request can be slow while the local model and embedding model load. Resume processing is synchronous in this prototype.

## 2. Configure and run the backend

From the project folder:

```powershell
cd backend
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

Set `DATABASE_URL` in `backend/.env`. Do not commit `.env` or real credentials.

Start FastAPI from the `backend` directory:

```powershell
uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

Useful endpoints:

- `http://127.0.0.1:8000/health/`
- `http://127.0.0.1:8000/docs`
- `http://127.0.0.1:8000/diagnostics/ollama-generation/`

## 3. Run the Streamlit frontend

Open a second terminal:

```powershell
cd frontend
..\backend\venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

The interface has two pages: **Manage Job Postings** and **Evaluate Candidates**. The evaluation page shows score and evidence-coverage metrics, requirement-level explanations and source excerpts, bias-screening limitations, extracted CV sections, and a per-job candidate leaderboard.

## 4. Run tests

From the project folder:

```powershell
cd backend
python -m unittest discover -s tests -p "test_*.py" -v
```

## 5. Data-management endpoints

- `DELETE /jobs/{job_id}/` removes a job posting and its evaluations, while preserving candidate records and uploaded files.
- `DELETE /candidates/{candidate_id}/` removes a candidate, all of their evaluations, and the uploaded PDF stored inside the application's upload directory.

## 6. Research limitations

The compatibility score is an experimental, weighted assessment of extracted job requirements against resume evidence. It is not a calibrated probability of hiring success. Evaluate it against human-labelled resume/job pairs. The current bias module only flags a small number of textual proxy indicators; it is not a complete fairness audit.
