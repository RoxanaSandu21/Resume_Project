"""Job-posting creation and management page."""
import streamlit as st

from api_client import api_request, response_detail


def render() -> None:
    st.header("📌 Manage Job Postings")

    with st.form("create_job_form", clear_on_submit=True):
        title = st.text_input("Job title", placeholder="e.g. IT Support Specialist")
        description = st.text_area(
            "Full job description",
            height=260,
            placeholder="Paste the complete job posting, including responsibilities and requirements.",
        )
        submitted = st.form_submit_button("Create job posting", type="primary")

    if submitted:
        if not title.strip() or not description.strip():
            st.warning("Enter both a job title and a job description.")
        else:
            try:
                response = api_request(
                    "POST",
                    "/jobs/",
                    json={"title": title.strip(), "description": description.strip()},
                )
                if response.ok:
                    st.success("Job posting created successfully.")
                    st.rerun()
                else:
                    st.error(f"Could not create job posting: {response_detail(response)}")
            except Exception as exc:
                st.error(f"Could not connect to the backend: {exc}")

    st.divider()
    st.subheader("📋 Existing Job Postings")

    try:
        response = api_request("GET", "/jobs/")
        response.raise_for_status()
        jobs = response.json()
    except Exception as exc:
        st.error(f"Could not load job postings: {exc}")
        return

    if not jobs:
        st.info("No job postings have been created yet.")
        return

    pending_delete = st.session_state.get("confirm_delete_job_id")
    for job in jobs:
        job_id = job["id"]
        with st.expander(f"{job.get('title', 'Untitled job')} (ID: {job_id})"):
            st.write(job.get("description", ""))
            st.caption(f"Job ID: {job_id}")

            if pending_delete == job_id:
                st.warning(
                    "Deleting this posting also removes its evaluations from the leaderboard. "
                    "Candidate records and uploaded files are retained."
                )
                confirm_col, cancel_col = st.columns(2)
                if confirm_col.button("Confirm delete", key=f"confirm_job_{job_id}", type="primary"):
                    try:
                        delete_response = api_request("DELETE", f"/jobs/{job_id}/")
                        if delete_response.ok:
                            st.session_state.pop("confirm_delete_job_id", None)
                            st.success("Job posting deleted.")
                            st.rerun()
                        else:
                            st.error(response_detail(delete_response))
                    except Exception as exc:
                        st.error(f"Could not delete the job posting: {exc}")
                if cancel_col.button("Cancel", key=f"cancel_job_{job_id}"):
                    st.session_state.pop("confirm_delete_job_id", None)
                    st.rerun()
            elif st.button("Delete job posting", key=f"delete_job_{job_id}"):
                st.session_state["confirm_delete_job_id"] = job_id
                st.rerun()
