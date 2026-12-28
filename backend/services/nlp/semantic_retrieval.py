"""Embedding-based retrieval of resume evidence for job requirements."""
from __future__ import annotations

from .core import *  # noqa: F401,F403

def _retrieve_evidence(job_requirements: list[dict], evidence_items: list[dict]) -> tuple[list[list[dict]], list[float]]:
    if not job_requirements or not evidence_items:
        return [[] for _ in job_requirements], [0.0 for _ in job_requirements]

    model = _get_embedding_model()
    requirement_texts = [f"{r['text']}. Source requirement: {r['source_text']}" for r in job_requirements]
    evidence_texts = [e["text"] for e in evidence_items]

    requirement_embeddings = model.encode(
        requirement_texts, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False
    )
    evidence_embeddings = model.encode(
        evidence_texts, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False
    )
    similarity_matrix = np.matmul(requirement_embeddings, evidence_embeddings.T)

    english_sample_index = next(
        (index for index, item in enumerate(evidence_items)
         if item.get("type") == "language_context" or item.get("is_english_writing_sample")),
        None,
    )
    retrieved_per_requirement: list[list[dict]] = []
    best_similarities: list[float] = []
    for requirement_index, row in enumerate(similarity_matrix):
        order = np.argsort(row)[::-1]
        best_similarities.append(float(row[order[0]]) if len(order) else 0.0)
        selected_indices = [
            int(idx) for idx in order
            if float(row[idx]) >= RETRIEVAL_MIN_SIMILARITY
        ][:TOP_EVIDENCE_PER_REQUIREMENT]

        requirement = job_requirements[requirement_index]
        requirement_text = f"{requirement['text']} {requirement['source_text']}".casefold()
        forced_indices: list[int] = []

        category = requirement.get("category", "other")
        for evidence_index, evidence_item in enumerate(evidence_items):
            names = evidence_item.get("skill_names", []) or []
            if evidence_item.get("skill_name"):
                names = list(names) + [evidence_item["skill_name"]]
            has_named_technology = any(
                _contains_skill_term(requirement_text, name)
                for name in names
            )
            if has_named_technology and evidence_item.get("type") in {
                "technical_skill", "domain_knowledge", "tool", "project_technology"
            }:
                forced_indices.append(evidence_index)
            if (
                category == "education"
                and evidence_item.get("type") in {"education", "resume_text"}
                and _education_requirement_matches(requirement_text, evidence_item)
            ):
                forced_indices.append(evidence_index)
            if _project_description_supports_requirement(requirement_text, evidence_item):
                forced_indices.append(evidence_index)

        if "english" in requirement_text:
            # Keep explicit language proficiency evidence; a generic writing sample
            # must not replace a structured English declaration.
            forced_indices = [
                index for index, item in enumerate(evidence_items)
                if item.get("type") == "language"
                and _evidence_support_level(requirement.get("text", ""), item) == "direct"
            ]
            if english_sample_index is not None:
                forced_indices.append(english_sample_index)
        elif (
            "speak" in requirement_text
            or "communication" in requirement_text
            or "communicat" in requirement_text
        ):
            # Keep both explicit communication duties and transferable people-facing
            # roles in the candidate set, even when their embedding rank is low.
            forced_indices = [
                index for index, item in enumerate(evidence_items)
                if _evidence_support_level(job_requirements[requirement_index]["text"], item)
                in {"direct", "contextual"}
            ]
        elif "troubleshoot" in requirement_text or "support environment" in requirement_text:
            # Preserve both explicit support/troubleshooting evidence and related
            # software-debugging duties; the latter can only support a partial result.
            forced_indices = [
                index for index, item in enumerate(evidence_items)
                if _evidence_support_level(job_requirements[requirement_index]["text"], item)
                in {"direct", "contextual"}
            ]
        elif "pressure" in requirement_text:
            forced_indices = [
                index for index, item in enumerate(evidence_items)
                if _evidence_support_level(job_requirements[requirement_index]["text"], item) == "direct"
            ]

        # Prefer rule-supported excerpts, then fill remaining slots with the best
        # semantic candidates. This changes retrieval only; the LLM and evidence
        # gates still decide whether a requirement is partial, matched, or missing.
        forced_indices = sorted(
            set(forced_indices),
            key=lambda idx: (
                0 if _evidence_support_level(job_requirements[requirement_index]["text"], evidence_items[idx]) == "direct" else 1,
                -float(row[idx]),
            ),
        )
        semantic_indices = [idx for idx in selected_indices if idx not in forced_indices]
        selected_indices = (forced_indices + semantic_indices)[:TOP_EVIDENCE_PER_REQUIREMENT]
        selected_indices.sort(key=lambda idx: float(row[idx]), reverse=True)

        retrieved = []
        for idx in selected_indices:
            similarity = float(row[idx])
            item = dict(evidence_items[idx])
            item["semantic_similarity"] = round(similarity, 4)
            retrieved.append(item)
        retrieved_per_requirement.append(retrieved)
    return retrieved_per_requirement, best_similarities