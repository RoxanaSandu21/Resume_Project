"""Reusable presentation components for evaluation results."""
from typing import Any

import streamlit as st


STATUS_PRESENTATION = {
    "matched": ("🟢", "Matched"),
    "partial": ("🟡", "Partially matched"),
    "missing": ("🔴", "Missing"),
}


def match_details_from_report(report: dict[str, Any] | None) -> dict[str, Any]:
    report = report or {}
    return report.get("match_details", report)


def show_evaluation_overview(
    report: dict[str, Any] | None,
    weighted_score: float | None = None,
) -> None:
    details = match_details_from_report(report)
    st.markdown("#### 📊 Evaluation overview")

    if weighted_score is not None:
        st.metric("Weighted compatibility", f"{float(weighted_score):.2f}%")

    evidence_count = int(details.get("evidence_covered_count", 0) or 0)
    requirements_count = int(details.get("requirements_total_count", 0) or 0)
    coverage_percent = float(details.get("evidence_coverage_percent", 0) or 0)
    fully_matched = int(details.get("fully_matched_count", 0) or 0)
    required_missing = int(details.get("required_missing_count", 0) or 0)
    required_score = details.get("required_criteria_score")

    columns = st.columns(4)
    columns[0].metric(
        "Evidence coverage",
        f"{evidence_count}/{requirements_count}",
        f"{coverage_percent:.2f}%",
        help="Requirements with at least one accepted evidence excerpt. This is not the compatibility score.",
    )
    columns[1].metric("Fully matched", fully_matched)
    columns[2].metric("Required without evidence", required_missing)
    columns[3].metric(
        "Required-only score",
        f"{float(required_score):.2f}%" if required_score is not None else "N/A",
    )
    st.caption(
        "Neither score is a hiring probability. The compatibility score is an experimental "
        "weighted assessment and needs validation against human-labelled examples."
    )

    explanation = details.get("explanation")
    if explanation:
        st.write(explanation)


def show_requirement_details(report: dict[str, Any] | None) -> None:
    details = match_details_from_report(report)
    requirements = details.get("requirement_details", []) or []

    st.markdown("#### 🔍 Requirement-by-requirement evidence")
    if not requirements:
        st.info("No requirement-level evidence was returned.")
        return

    grouped = {
        "Matched": [item for item in requirements if item.get("status") == "matched"],
        "Partially matched": [item for item in requirements if item.get("status") == "partial"],
        "Missing": [item for item in requirements if item.get("status") == "missing"],
    }
    summary_columns = st.columns(3)
    for column, (label, items) in zip(summary_columns, grouped.items()):
        column.metric(label, len(items))

    for index, item in enumerate(requirements, start=1):
        status = item.get("status", "missing")
        icon, status_label = STATUS_PRESENTATION.get(status, ("⚪", status.title()))
        priority = str(item.get("priority", "unspecified")).replace("_", " ").title()
        title = item.get("requirement", "Untitled requirement")

        with st.expander(f"{icon} {index}. {title} — {status_label}"):
            columns = st.columns(3)
            columns[0].write(f"**Status:** {status_label}")
            columns[1].write(f"**Priority:** {priority}")
            columns[2].write(f"**Category:** {item.get('category', 'Other')}")

            score = item.get("score")
            similarity = item.get("semantic_similarity")
            st.write(f"**Requirement score:** {score if score is not None else 'N/A'}%")
            if similarity is not None:
                st.caption(
                    f"Top retrieval similarity: {similarity}%. Similarity is a retrieval signal, not a probability."
                )

            source_text = item.get("source_text")
            if source_text:
                st.markdown("**Original job-post statement**")
                st.info(source_text)

            explanation = item.get("explanation")
            if explanation:
                st.markdown("**Assessment explanation**")
                st.write(explanation)

            evidence = item.get("evidence", []) or []
            st.markdown("**Accepted CV evidence**")
            if not evidence:
                st.write("No supporting resume excerpt was accepted for this requirement.")
            else:
                for evidence_item in evidence:
                    label = evidence_item.get("label") or evidence_item.get("type") or "CV excerpt"
                    st.markdown(f"**{label}**")
                    st.text(evidence_item.get("quote", ""))
                    evidence_similarity = evidence_item.get("semantic_similarity")
                    if evidence_similarity is not None:
                        value = float(evidence_similarity)
                        if 0 <= value <= 1:
                            value *= 100
                        st.caption(f"Retrieval similarity: {value:.1f}%")


def show_bias_screening(report: dict[str, Any] | None) -> None:
    report = report or {}
    st.markdown("#### 🛡️ Textual proxy-indicator screening")
    level = report.get("bias_level", "Not available")
    columns = st.columns(3)
    columns[0].metric("Screening level", level)
    columns[1].metric("Indicators flagged", report.get("risk_score_factors", 0))
    columns[2].metric("Detected fields", len(report.get("detected_fields", []) or []))

    warnings = report.get("warnings", []) or []
    if warnings:
        for warning in warnings:
            st.warning(warning)
    else:
        st.info(
            "No configured textual indicators were detected. This does not establish that the "
            "resume or the matching algorithm is free from bias."
        )

    note = report.get("scope_note")
    recommendation = report.get("recommendation")
    if recommendation:
        st.write(recommendation)
    if note:
        st.caption(note)


def show_extracted_information(extracted: dict[str, Any] | None) -> None:
    extracted = extracted or {}
    st.markdown("#### 📄 Extracted candidate information")
    sections = st.tabs(
        ["Skills", "Experience", "Education", "Projects", "Certifications", "Languages"]
    )

    with sections[0]:
        items = extracted.get("skills", []) or []
        if not items:
            st.info("No structured skills were extracted.")
        for item in items:
            st.markdown(f"- **{item.get('name', 'Unnamed skill')}** — {item.get('category', 'Unclassified')}")
            if item.get("evidence"):
                st.caption(item["evidence"])

    with sections[1]:
        items = extracted.get("experience", []) or []
        if not items:
            st.info("No work experience entries were extracted.")
        for item in items:
            st.markdown(
                f"**{item.get('role', 'Unspecified role')}** — "
                f"{item.get('organization', 'Unspecified organization')}"
            )
            st.caption(item.get("dates", "Dates not specified"))
            responsibilities = item.get("responsibilities", []) or []
            for responsibility in responsibilities:
                st.markdown(f"- {responsibility}")
            if item.get("evidence"):
                with st.expander("Source excerpt"):
                    st.text(item["evidence"])

    with sections[2]:
        items = extracted.get("education", []) or []
        if not items:
            st.info("No education entries were extracted.")
        for item in items:
            st.markdown(f"**{item.get('qualification') or 'Qualification not specified'}**")
            st.write(item.get("institution", "Institution not specified"))
            st.caption(item.get("dates", "Dates not specified"))
            if item.get("evidence"):
                with st.expander("Source excerpt"):
                    st.text(item["evidence"])

    with sections[3]:
        items = extracted.get("projects", []) or []
        if not items:
            st.info("No projects were extracted.")
        for item in items:
            st.markdown(f"**{item.get('name', 'Unnamed project')}**")
            for description in item.get("description", []) or []:
                st.write(description)
            technologies = item.get("technologies", []) or []
            if technologies:
                st.caption("Technologies: " + ", ".join(technologies))
            if item.get("evidence"):
                with st.expander("Source excerpt"):
                    st.text(item["evidence"])

    with sections[4]:
        items = extracted.get("certifications", []) or []
        if not items:
            st.info("No certifications were extracted.")
        for item in items:
            st.markdown(f"**{item.get('name', 'Unnamed certification')}**")
            issuer = item.get("issuer")
            date = item.get("date")
            if issuer or date:
                st.caption(" · ".join(value for value in (issuer, date) if value))
            if item.get("evidence"):
                st.text(item["evidence"])

    with sections[5]:
        items = extracted.get("languages", []) or []
        if not items:
            st.info("No language entries were extracted.")
        for item in items:
            st.markdown(f"- **{item.get('name', 'Unspecified language')}**")
            if item.get("evidence"):
                st.caption(item["evidence"])


def show_full_evaluation(
    report: dict[str, Any] | None,
    weighted_score: float | None = None,
) -> None:
    show_evaluation_overview(report, weighted_score)
    st.divider()
    show_requirement_details(report)
    st.divider()
    show_bias_screening(report)
