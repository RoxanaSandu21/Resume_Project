"""Resume upload, evaluation results, and candidate leaderboard page."""
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import requests
import streamlit as st

from api_client import PROCESSING_TIMEOUT, api_request, response_detail
from ui.components import show_extracted_information, show_full_evaluation


def _load_jobs() -> list[dict[str, Any]] | None:
    try:
        response = api_request("GET", "/jobs/")
        response.raise_for_status()
        return response.json()
    except Exception as exc:
        st.error(f"Could not load job postings: {exc}")
        return None


def _show_backend_processing_help() -> None:
    st.caption(
        "The browser waits for the FastAPI backend to finish. The first request can take "
        "longer while Ollama and the embedding model load. Check the backend terminal for "
        "the current NLP stage and timing details."
    )


def _render_upload_form(jobs: list[dict[str, Any]]) -> None:
    st.header("📂 Resume Upload and Compatibility Analysis")

    job_labels = {
        f"{job.get('title', 'Untitled job')} (ID: {job['id']})": job["id"]
        for job in jobs
    }
    selected_label = st.selectbox("Target job", list(job_labels))
    selected_job_id = job_labels[selected_label]

    uploaded_file = st.file_uploader(
        "Upload a resume in PDF format",
        type=["pdf"],
        help="Upload a text-based PDF resume. The backend enforces a 10 MB limit.",
    )
    _show_backend_processing_help()

    if uploaded_file is None:
        return

    if st.button("Process and evaluate resume", type="primary", use_container_width=True):
        files = {
            "file": (
                uploaded_file.name,
                uploaded_file.getvalue(),
                "application/pdf",
            )
        }
        response = None
        started = time.monotonic()

        try:
            with st.status(
                "Processing resume with the local Ollama model...",
                expanded=True,
            ) as status:
                st.write("1. Extracting PDF text")
                st.write("2. Extracting structured candidate information")
                st.write("3. Extracting job requirements and comparing evidence")
                st.write("4. Running textual proxy-indicator screening")
                timer = st.empty()

                with ThreadPoolExecutor(max_workers=1) as executor:
                    future = executor.submit(
                        api_request,
                        "POST",
                        f"/jobs/{selected_job_id}/upload-cv/",
                        files=files,
                        timeout=PROCESSING_TIMEOUT,
                    )
                    while not future.done():
                        elapsed = time.monotonic() - started
                        timer.caption(f"Elapsed time: {elapsed:.0f} seconds")
                        time.sleep(1)
                    response = future.result()

                elapsed = time.monotonic() - started
                timer.caption(f"Backend response received after {elapsed:.1f} seconds.")
                if response.ok:
                    status.update(
                        label=f"Resume processed successfully in {elapsed:.1f} seconds.",
                        state="complete",
                        expanded=False,
                    )
                else:
                    status.update(
                        label="Resume processing failed.",
                        state="error",
                        expanded=True,
                    )

            if response is not None and response.ok:
                result = response.json()
                st.success(
                    f"Resume processed successfully for {result.get('full_name', 'the candidate')}."
                )
                st.divider()
                st.subheader("📊 Evaluation Results")
                report = result.get("bias_report") or {}
                show_full_evaluation(report, result.get("match_score"))
                st.divider()
                show_extracted_information(result.get("extracted_information") or {})
            elif response is not None:
                st.error(f"Resume processing failed: {response_detail(response)}")

        except requests.exceptions.Timeout:
            st.error(
                "The request timed out. Check the backend terminal and confirm that "
                "Ollama is running with the configured model."
            )
        except requests.exceptions.RequestException as exc:
            st.error(f"Resume-processing request failed: {exc}")
        except Exception as exc:
            st.error(f"Unexpected error while processing the resume: {exc}")


def _render_leaderboard(job_id: int) -> None:
    st.divider()
    st.subheader("🏆 Candidate Leaderboard")

    try:
        response = api_request("GET", f"/jobs/{job_id}/leaderboard/")
        response.raise_for_status()
        candidates = response.json()
    except Exception as exc:
        st.error(f"Could not load the candidate leaderboard: {exc}")
        return

    if not candidates:
        st.info("No resumes have been evaluated for this job yet.")
        return

    st.caption(
        "Candidates are ordered by weighted compatibility. Scores are experimental "
        "evidence-based assessments, not probabilities of being hired."
    )
    pending_delete = st.session_state.get("confirm_delete_candidate_id")

    for rank, candidate in enumerate(candidates, start=1):
        score = float(candidate.get("match_score", 0) or 0)
        name = candidate.get("full_name") or "Unknown candidate"
        candidate_id = candidate["candidate_id"]

        with st.expander(f"#{rank} — {name} (Score: {score:.2f}%)"):
            columns = st.columns(3)
            columns[0].write(f"**Email:** {candidate.get('email') or 'Unspecified'}")
            columns[1].write(f"**Phone:** {candidate.get('phone') or 'Unspecified'}")
            columns[2].write(f"**Submitted:** {candidate.get('submitted_at') or 'Unknown'}")

            report = candidate.get("bias_report") or {}
            show_full_evaluation(report, score)

            if pending_delete == candidate_id:
                st.warning(
                    "This removes the candidate, their evaluations across all jobs, "
                    "and the uploaded PDF from the application's upload folder."
                )
                confirm_col, cancel_col = st.columns(2)
                if confirm_col.button(
                    "Confirm delete candidate",
                    key=f"confirm_candidate_{candidate_id}",
                    type="primary",
                ):
                    try:
                        delete_response = api_request(
                            "DELETE",
                            f"/candidates/{candidate_id}/",
                        )
                        if delete_response.ok:
                            st.session_state.pop("confirm_delete_candidate_id", None)
                            st.success("Candidate and associated evaluations deleted.")
                            st.rerun()
                        else:
                            st.error(response_detail(delete_response))
                    except Exception as exc:
                        st.error(f"Could not delete the candidate: {exc}")
                if cancel_col.button("Cancel", key=f"cancel_candidate_{candidate_id}"):
                    st.session_state.pop("confirm_delete_candidate_id", None)
                    st.rerun()
            elif st.button(
                "Delete candidate",
                key=f"delete_candidate_{candidate_id}",
            ):
                st.session_state["confirm_delete_candidate_id"] = candidate_id
                st.rerun()


def render() -> None:
    st.header("Evaluate Candidates")
    jobs = _load_jobs()
    if jobs is None:
        return
    if not jobs:
        st.info("Create a job posting under **Manage Job Postings** before uploading resumes.")
        return

    job_labels = {
        f"{job.get('title', 'Untitled job')} (ID: {job['id']})": job["id"]
        for job in jobs
    }
    selected_label = st.selectbox(
        "Select a job for the leaderboard",
        list(job_labels),
        key="leaderboard_job_select",
    )
    selected_job_id = job_labels[selected_label]

    _render_upload_form(jobs)
    _render_leaderboard(selected_job_id)
