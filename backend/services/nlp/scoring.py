"""Weighted compatibility scoring and evidence coverage aggregation."""
from __future__ import annotations

from .core import *  # noqa: F401,F403

def _calculate_weighted_match_score(requirement_details: list[dict]) -> float:
    """Calculate the overall weighted score from finalized requirement assessments."""
    weighted_total = 0.0
    total_weight = 0.0
    for item in requirement_details:
        priority = item.get("priority", "unspecified")
        weight = PRIORITY_WEIGHTS.get(priority, PRIORITY_WEIGHTS["unspecified"])
        weighted_total += float(item.get("score", 0) or 0) * weight
        total_weight += weight
    return round(weighted_total / total_weight, 2) if total_weight else 0.0


def _calculate_evidence_coverage(requirement_details: list[dict]) -> dict:
    """Summarize how many requirements have source-backed assessment evidence."""
    total = len(requirement_details)
    covered = sum(
        1
        for item in requirement_details
        if item.get("status") in {"matched", "partial"} and item.get("evidence")
    )
    fully_matched = sum(1 for item in requirement_details if item.get("status") == "matched")
    required_items = [
        item for item in requirement_details
        if item.get("priority") == "required"
    ]
    required_weight = PRIORITY_WEIGHTS["required"]
    required_total_weight = len(required_items) * required_weight
    required_weighted_score = sum(
        float(item.get("score", 0) or 0) * required_weight
        for item in required_items
    )
    required_criteria_score = (
        round(required_weighted_score / required_total_weight, 2)
        if required_total_weight else 0.0
    )
    required_missing = sum(
        1
        for item in required_items
        if item.get("status") == "missing"
    )
    return {
        "evidence_covered_count": covered,
        "requirements_total_count": total,
        "evidence_coverage_percent": round((covered / total) * 100, 2) if total else 0.0,
        "fully_matched_count": fully_matched,
        "required_missing_count": required_missing,
        "required_criteria_score": required_criteria_score,
        "required_criteria_count": len(required_items),
    }


def calculate_hybrid_match_score(
    job_description: str,
    cv_text: str,
    job_title: str = "",
    cv_data: dict | None = None,
) -> dict:
    """Extract requirements/evidence, compare them, and aggregate an explainable score."""
    if not cv_text or not cv_text.strip():
        return {
            "score": 0.0,
            "matched_skills": [],
            "partial_requirements": [],
            "missing_skills": [],
            "requirement_details": [],
            "required_missing": [],
            "explanation": "Empty CV text.",
            "semantic_similarity": 0.0,
            "scoring_method": "not_computed",
            "extracted_requirements_count": 0,
            "extracted_cv_skills_count": 0,
            "evidence_covered_count": 0,
            "requirements_total_count": 0,
            "evidence_coverage_percent": 0.0,
            "fully_matched_count": 0,
            "required_missing_count": 0,
            "required_criteria_score": 0.0,
            "required_criteria_count": 0,
        }

    job_data = extract_job_information(job_description, job_title)
    if cv_data is None:
        cv_data = extract_cv_information(cv_text)

    requirements = job_data["requirements"]
    evidence_items = _build_cv_evidence(cv_data, cv_text)
    retrieved, best_similarities = _retrieve_evidence(requirements, evidence_items)
    candidate_counts = [len(items) for items in retrieved]
    print(
        f"[NLP][{_CURRENT_REQUEST_ID.get()}] Evidence retrieval: "
        f"{sum(candidate_counts)} candidate excerpts across {len(requirements)} requirements; "
        f"requirements_with_candidates={sum(count > 0 for count in candidate_counts)}/"
        f"{len(requirements)}; empty={sum(count == 0 for count in candidate_counts)}.",
        flush=True,
    )

    assessment_by_index: dict[int, dict] = {}
    scoring_method = "embedding_retrieval_and_local_llm_evidence_assessment"
    try:
        assessment_by_index = _llm_assess_requirements(requirements, retrieved)
    except Exception:
        # If assessment call fails, still return transparent semantic fallback scores.
        scoring_method = "embedding_fallback_only"

    requirement_details = []
    deterministic_override_count = 0

    for index, requirement in enumerate(requirements):
        candidates = retrieved[index]
        assessment = assessment_by_index.get(index)
        valid_candidate_ids = {item["id"] for item in candidates}

        support_levels = {
            item["id"]: _evidence_support_level(requirement["text"], item)
            for item in candidates
        }

        rule_assessment = _deterministic_requirement_assessment(requirement, candidates)
        llm_ids = (assessment or {}).get("evidence_ids", [])
        llm_selected = [
            item for item in candidates
            if item["id"] in llm_ids and support_levels.get(item["id"]) in {"direct", "contextual"}
        ]
        only_skill_or_project_evidence = bool(llm_selected) and all(
            _is_skill_or_project_only_evidence(item)
            for item in llm_selected
        )

        if rule_assessment is not None:
            rule_evidence_ids = set(rule_assessment.get("evidence_ids", []))
            llm_selected_ids = {item["id"] for item in llm_selected}
            should_override = (
                requirement.get("category") == "education"
                or assessment is None
                or assessment.get("status") == "missing"
                or not llm_selected
                or (assessment.get("status") == "matched" and only_skill_or_project_evidence)
                or (
                    bool(rule_evidence_ids)
                    and not rule_evidence_ids.intersection(llm_selected_ids)
                )
            )
            if should_override:
                assessment = rule_assessment
                deterministic_override_count += 1
        elif (
            assessment is not None
            and assessment.get("status") == "matched"
            and _requirement_mentions_minimum_years(
                f"{requirement.get('text', '')} {requirement.get('source_text', '')}"
            )
            and only_skill_or_project_evidence
        ):
            # Project/tool usage can be relevant, but cannot prove a requested
            # minimum number of professional experience years.
            assessment = {
                "status": "partial",
                "score": 50,
                "evidence_ids": [item["id"] for item in llm_selected],
                "explanation": (
                    "The CV shows relevant project or listed-technology use, but does not "
                    "establish the requested professional experience duration."
                ),
            }
            deterministic_override_count += 1

        valid_evidence_ids: list[str] = []
        status = "missing"
        score = 0
        explanation = (
            "No supporting resume excerpt was selected for this requirement, so the "
            "system cannot count it as a match. This is not proof the candidate lacks "
            "the skill; it means the current analysis found no usable evidence."
        )

        # English CV text is a writing sample only. It can support written use of
        # English, but never the spoken or excellent-proficiency part by itself.
        english_context = next(
            (item for item in candidates
             if (item.get("type") == "language_context" or item.get("is_english_writing_sample"))
             and support_levels.get(item["id"]) == "contextual"),
            None,
        )
        english_direct_ids = []
        if assessment is not None:
            english_direct_ids = [
                evidence_id for evidence_id in assessment.get("evidence_ids", [])
                if evidence_id in valid_candidate_ids
                and support_levels.get(evidence_id) == "direct"
            ]

        if "english" in requirement["text"].casefold() and english_direct_ids:
            # An explicit English level/ability statement takes precedence over
            # the weaker signal that the CV happens to be written in English.
            valid_evidence_ids = english_direct_ids
            status = assessment.get("status", "missing")
            score = int(assessment.get("score", 0))
            explanation = (assessment.get("explanation") or "").strip()
            if status == "matched":
                score = min(100, max(70, score))
            elif status == "partial":
                score = min(69, max(30, score))
            else:
                status, score = "missing", 0
                valid_evidence_ids = []

            # A bare level such as "English — Fluent" does not separately prove
            # both spoken and written ability when the job explicitly asks for both.
            requirement_lower = (
                f"{requirement.get('text', '')} {requirement.get('source_text', '')}"
            ).casefold()
            explicit_quote = " ".join(
                item.get("quote", "").casefold()
                for item in candidates
                if item.get("id") in valid_evidence_ids
            )
            asks_spoken_and_written = (
                "spoken" in requirement_lower and "written" in requirement_lower
            )
            proves_both_modes = (
                bool(re.search(r"\b(spoken|speaking)\b", explicit_quote))
                and bool(re.search(r"\b(written|writing)\b", explicit_quote))
            )
            if status == "matched" and asks_spoken_and_written and not proves_both_modes:
                status, score = "partial", 60
                explanation = (
                    "The CV states an English proficiency level, but does not separately "
                    "confirm both spoken and written ability as requested."
                )
        elif "english" in requirement["text"].casefold() and english_context is not None:
            valid_evidence_ids = [english_context["id"]]
            status, score = "partial", 50
            explanation = (
                "The resume contains substantive English-language text, which is evidence "
                "of written use of English. The resume excerpt does not independently "
                "establish spoken proficiency or an excellent level."
            )
        else:
            selected_ids = []
            if assessment is not None:
                selected_ids = [
                    evidence_id for evidence_id in assessment.get("evidence_ids", [])
                    if evidence_id in valid_candidate_ids
                    and support_levels.get(evidence_id) in {"direct", "contextual"}
                ]

            selected_direct_ids = [
                evidence_id for evidence_id in selected_ids
                if support_levels.get(evidence_id) == "direct"
            ]

            communication_context = next(
                (item for item in candidates
                 if support_levels.get(item["id"]) == "contextual"),
                None,
            ) if (
                "speak" in requirement["text"].casefold()
                or "communication" in requirement["text"].casefold()
                or "communicat" in requirement["text"].casefold()
            ) else None

            troubleshooting_context = next(
                (item for item in candidates
                 if support_levels.get(item["id"]) == "contextual"),
                None,
            ) if (
                "troubleshoot" in requirement["text"].casefold()
                or "support environment" in requirement["text"].casefold()
            ) else None

            if communication_context is not None and not selected_direct_ids:
                valid_evidence_ids = [communication_context["id"]]
                status, score = "partial", 50
                role_label = communication_context.get("label") or ""
                if not role_label or role_label == "Original resume excerpt":
                    role_match = re.search(
                        r"\b((?:business )?sales advisor|sales representative|sales consultant|"
                        r"brand ambassador|customer service advisor|client advisor|teacher|"
                        r"tutor|instructor|trainer|lecturer|educator)\b",
                        communication_context.get("quote", ""),
                        re.IGNORECASE,
                    )
                    role_label = role_match.group(1) if role_match else "the listed people-facing role"
                explanation = (
                    f"The CV lists {role_label}, which is relevant people-facing experience "
                    "and provides transferable context for communication. The available "
                    "excerpt does not establish the exact level of confidence or direct IT-user "
                    "support requested."
                )
            elif troubleshooting_context is not None and not selected_direct_ids:
                valid_evidence_ids = [troubleshooting_context["id"]]
                status, score = "partial", 50
                explanation = (
                    "The CV describes related software debugging or issue-resolution work, "
                    "which is transferable to troubleshooting. The excerpt does not establish "
                    "that this work took place in an IT support, help-desk, or service-desk "
                    "environment."
                )
            elif assessment is not None:
                valid_evidence_ids = selected_direct_ids
                status = assessment.get("status", "missing")
                score = int(assessment.get("score", 0))
                explanation = (assessment.get("explanation") or "").strip()

                if not valid_evidence_ids or status == "missing":
                    status, score = "missing", 0
                    valid_evidence_ids = []
                    explanation = (
                        "No supporting resume excerpt was selected for this requirement, so the "
                        "system cannot count it as a match. This is not proof the candidate lacks "
                        "the skill; it means the current analysis found no usable evidence."
                    )
                elif status == "matched":
                    score = min(100, max(70, score))
                elif status == "partial":
                    score = min(69, max(30, score))
                else:
                    status, score = "missing", 0
                    valid_evidence_ids = []
            else:
                # Similarity alone must never award points when the local assessor fails.
                status, score = "missing", 0

        selected_evidence = [item for item in candidates if item["id"] in valid_evidence_ids]
        priority = requirement.get("priority", "unspecified")

        requirement_details.append({
            "requirement": requirement["text"],
            "source_text": requirement["source_text"],
            "category": requirement["category"],
            "priority": priority,
            "status": status,
            "score": score,
            "semantic_similarity": round(best_similarities[index] * 100, 1),
            "evidence": [
                {
                    "label": item["label"],
                    "type": item["type"],
                    "quote": item["quote"],
                    "semantic_similarity": item["semantic_similarity"],
                }
                for item in selected_evidence
            ],
            "explanation": explanation,
        })

    if deterministic_override_count:
        print(
            f"[NLP][{_CURRENT_REQUEST_ID.get()}] Applied "
            f"{deterministic_override_count} source-grounded deterministic evidence overrides.",
            flush=True,
        )

    final_score = _calculate_weighted_match_score(requirement_details)
    matched = [item["requirement"] for item in requirement_details if item["status"] == "matched"]
    partial = [item["requirement"] for item in requirement_details if item["status"] == "partial"]
    missing = [item["requirement"] for item in requirement_details if item["status"] == "missing"]
    required_missing = [
        item["requirement"] for item in requirement_details
        if item["priority"] == "required" and item["status"] == "missing"
    ]
    avg_semantic = round(float(np.mean(best_similarities)) * 100, 1) if best_similarities else 0.0
    coverage_metrics = _calculate_evidence_coverage(requirement_details)

    explanation = (
        f"Evaluated {len(requirement_details)} requirements: {len(matched)} matched, "
        f"{len(partial)} partially matched, and {len(missing)} without sufficient evidence. "
        "The score is a weighted aggregation of requirement-level assessments; "
        "it is not the probability of being hired and must be validated on labeled data."
    )
    if required_missing:
        explanation += f" Required criteria without sufficient evidence: {len(required_missing)}."

    return {
        "score": final_score,
        "matched_skills": matched,  # Kept for compatibility with the existing Streamlit UI.
        "partial_requirements": partial,
        "missing_skills": missing,  # Kept for compatibility with the existing Streamlit UI.
        "required_missing": required_missing,
        "requirement_details": requirement_details,
        "explanation": explanation,
        "semantic_similarity": avg_semantic,
        "scoring_method": scoring_method,
        "extracted_requirements_count": len(requirements),
        "extracted_cv_skills_count": len(cv_data.get("skills", [])),
        **coverage_metrics,
    }