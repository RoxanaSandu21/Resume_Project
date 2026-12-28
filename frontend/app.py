"""Streamlit entry point for the Ollama-based resume matching prototype."""
import requests
import streamlit as st

from api_client import API_URL, CONNECT_TIMEOUT, api_request
from ui.pages import evaluate_candidates, manage_jobs


def show_backend_startup_help() -> None:
    st.error(f"Cannot connect to the FastAPI backend at `{API_URL}`.")
    st.write(
        "The Streamlit frontend and FastAPI backend run as separate processes. "
        "Start the backend in a second terminal and keep it running."
    )
    st.code(
        "cd backend\n"
        ".\\venv\\Scripts\\Activate.ps1\n"
        "uvicorn main:app --reload --host 127.0.0.1 --port 8000",
        language="powershell",
    )
    st.caption(
        "The backend also needs a valid DATABASE_URL and a running Ollama service "
        "with the configured model installed."
    )


def main() -> None:
    st.set_page_config(
        page_title="Resume-Job Compatibility and Bias Evaluation",
        page_icon="📄",
        layout="wide",
    )
    st.title("📄 Resume-Job Compatibility Scoring and Bias Evaluation")
    st.caption(
        "Master's dissertation prototype — Ollama-based structured extraction, "
        "evidence retrieval, explainable compatibility scoring, and textual "
        "proxy-indicator screening."
    )

    st.sidebar.markdown("### Navigation")
    page = st.sidebar.radio(
        "Go to",
        ["Manage Job Postings", "Evaluate Candidates"],
        label_visibility="collapsed",
    )
    st.sidebar.divider()
    st.sidebar.caption("Local Ollama processing can take several minutes.")
    if st.sidebar.button("Test Ollama generation", use_container_width=True):
        try:
            response = api_request(
                "GET",
                "/diagnostics/ollama-generation/",
                timeout=(CONNECT_TIMEOUT[0], 150),
            )
            if response.ok:
                diagnostic = response.json()
                if diagnostic.get("status") == "ok":
                    st.sidebar.success(
                        f"Ollama responded in {diagnostic.get('elapsed_seconds', 'N/A')} seconds."
                    )
                else:
                    st.sidebar.error(diagnostic.get("message", "Ollama test failed."))
            else:
                st.sidebar.error(f"Diagnostic failed: {response.text}")
        except requests.RequestException as exc:
            st.sidebar.error(f"Could not reach the backend: {exc}")

    try:
        health = api_request("GET", "/health/", timeout=CONNECT_TIMEOUT)
        health.raise_for_status()
    except requests.RequestException:
        show_backend_startup_help()
        st.stop()

    if page == "Manage Job Postings":
        manage_jobs.render()
    else:
        evaluate_candidates.render()


if __name__ == "__main__":
    main()
