"""Deterministic evidence-support rules for individual job requirements."""
from __future__ import annotations

from .core import *  # noqa: F401,F403

def _contains_skill_term(text: str, skill_name: str) -> bool:
    """Match a named technology as a normalized whole phrase, not a substring."""
    source = f" {_normalized_for_grounding(text)} "
    target = _normalized_for_grounding(skill_name)
    if not target:
        return False
    if f" {target} " in source:
        return True
    tokens = target.split()
    while tokens and tokens[-1] in {"database", "db", "api", "framework", "library"}:
        tokens.pop()
    shortened = " ".join(tokens)
    return bool(shortened and f" {shortened} " in source)


def _education_requirement_matches(requirement_text: str, evidence_item: dict) -> bool:
    requirement = _normalized_for_grounding(requirement_text)
    evidence = _normalized_for_grounding(
        f"{evidence_item.get('label', '')} {evidence_item.get('quote', '')}"
    )
    field_terms = (
        "computer science", "programming", "informatics", "software development",
        "software engineering", "information technology", "information systems", "computing",
    )
    return any(term in requirement and term in evidence for term in field_terms)


def _project_description_supports_requirement(requirement_text: str, evidence_item: dict) -> bool:
    """Allow project evidence for general software/team capabilities, not specialist operations."""
    requirement = _normalized_for_grounding(requirement_text)
    quote = (evidence_item.get("quote") or "").casefold()
    if evidence_item.get("type") != "project_description":
        return False

    # A generic project/team reference must never satisfy a specialist infrastructure
    # requirement. Those require evidence of the relevant technology or operation itself.
    specialist_patterns = (
        r"\bdevops\b",
        r"\b(?:docker|kubernetes|rancher|portworx|containeri[sz]ation)\b",
        r"\bcloud (?:administration|resources?)\b|\b(?:azure|aws|gcp|google cloud)\b",
        r"\binfrastructure as code\b|\biac\b|\bterraform\b|\bansible\b|\barm templates?\b",
        r"\b(?:networking concepts?|vnets?|subnets?|nsgs?|asgs?|route tables?|firewalls?)\b",
        r"\b(?:monitoring alerts?|alerting|auto[- ]?heal|monitoring standards)\b",
        r"\bsecurity vulnerabilit(?:y|ies)\b",
        r"\b(?:build|deployment|release) automation\b|\bci/?cd\b",
    )
    if any(re.search(pattern, requirement, re.IGNORECASE) for pattern in specialist_patterns):
        return False

    if re.search(r"\b(?:software development|foundation|programming knowledge)\b", requirement):
        has_build_action = bool(re.search(
            r"\b(built|build|developed|designed|implemented|created|programmed)\b",
            quote,
        ))
        has_software_context = bool(re.search(
            r"\b(application|app|web|mobile|software|game|simulator|program)\b",
            quote,
        ))
        if has_build_action and has_software_context:
            return True

    # Accept explicit teamwork requirements, not every technical requirement that
    # happens to mention a team (for example, "DevOps standards used by multiple teams").
    is_general_team_requirement = bool(re.search(
        r"\b(team environment|teamwork|team player|work in (?:an? )?team|"
        r"work collaboratively|collaboration skills|collaborate with)\b",
        requirement,
    ))
    if is_general_team_requirement and re.search(
        r"\b(team|collaborat|shared tasks|regular feedback)\b",
        quote,
    ):
        return True
    return False


def _is_skill_or_project_only_evidence(item: dict) -> bool:
    """Identify evidence that proves a named skill/project use, not professional tenure."""
    evidence_type = item.get("type")
    if evidence_type in {
        "technical_skill", "domain_knowledge", "tool",
        "project_technology", "project_description",
    }:
        return True

    if evidence_type != "resume_text":
        return False

    quote = item.get("quote") or ""
    for line in quote.splitlines():
        cleaned = _strip_bullet_prefix(line.strip())
        if _SKILL_SECTION_PATTERN.match(cleaned) or _PROJECT_TECHNOLOGY_LABEL_PATTERN.search(cleaned):
            return True
    return False



def _deterministic_requirement_assessment(
    requirement: dict,
    candidates: list[dict],
) -> dict | None:
    """Recover conservative partial matches from explicit source-grounded CV evidence."""
    requirement_text = f"{requirement.get('text', '')} {requirement.get('source_text', '')}"
    category = requirement.get("category", "other")

    if category == "education":
        relevant = [
            item for item in candidates
            if item.get("type") in {"education", "resume_text"}
            and _education_requirement_matches(requirement_text, item)
        ]
        if relevant:
            completed_degree_items = []
            degree_pattern = r"\b(bachelor(?:'s)?|bsc|b\.sc\.|bs degree|master(?:'s)?|msc|m\.sc\.)\b"
            ongoing_pattern = r"\b(present|current|ongoing|in progress|expected)\b"
            faculty_program_pattern = r"\b(?:faculty|facultatea)\b.{0,100}\b(?:computer science|informatics|software|computing|information technology)\b"
            university_pattern = r"\b(?:university|universitatea|universita)\b"
            completed_date_range_pattern = r"\b(?:19|20)\d{2}\b.{0,60}\b(?:19|20)\d{2}\b"

            for item in relevant:
                item_text = f"{item.get('label', '')} {item.get('quote', '')}"
                if item.get("type") != "education" or re.search(
                    ongoing_pattern, item_text, re.IGNORECASE
                ):
                    continue

                explicitly_named_degree = bool(
                    re.search(degree_pattern, item_text, re.IGNORECASE)
                )
                completed_university_program = (
                    re.search(faculty_program_pattern, item_text, re.IGNORECASE)
                    and re.search(university_pattern, item_text, re.IGNORECASE)
                    and re.search(completed_date_range_pattern, item_text)
                )
                if explicitly_named_degree or completed_university_program:
                    completed_degree_items.append(item)

            if completed_degree_items:
                return {
                    "status": "matched",
                    "score": 85,
                    "evidence_ids": [item["id"] for item in completed_degree_items],
                    "explanation": (
                        "The CV records completed university study in the requested field; "
                        "the faculty/program wording is accepted as equivalent degree evidence."
                    ),
                }
            return {
                "status": "partial",
                "score": 50,
                "evidence_ids": [item["id"] for item in relevant],
                "explanation": (
                    "The CV shows relevant study, but the available education entry does not "
                    "establish a completed university qualification."
                ),
            }

    if "english" in requirement_text.casefold():
        explicit_language_items = [
            item for item in candidates
            if item.get("type") == "language"
            and _evidence_support_level(requirement.get("text", ""), item) == "direct"
        ]
        if explicit_language_items:
            return {
                "status": "partial",
                "score": 60,
                "evidence_ids": [item["id"] for item in explicit_language_items],
                "explanation": (
                    "The CV explicitly states an English proficiency level, but does not "
                    "separately establish every spoken and written criterion requested."
                ),
            }

    if "troubleshoot" in requirement_text.casefold() or "support environment" in requirement_text.casefold():
        direct_support_items = [
            item for item in candidates
            if item.get("type") in {"experience", "experience_responsibility"}
            and _evidence_support_level(requirement.get("text", ""), item) == "direct"
        ]
        if direct_support_items:
            if _requirement_mentions_minimum_years(requirement_text):
                return {
                    "status": "partial",
                    "score": 60,
                    "evidence_ids": [item["id"] for item in direct_support_items],
                    "explanation": (
                        "The CV describes troubleshooting in a support role, but the evidence does not "
                        "establish the minimum duration requested."
                    ),
                }
            return {
                "status": "matched",
                "score": 80,
                "evidence_ids": [item["id"] for item in direct_support_items],
                "explanation": (
                    "The CV describes troubleshooting tasks within a named IT support or service-desk role."
                ),
            }

    matching_technology_items = []
    matching_names: list[str] = []
    for item in candidates:
        names = item.get("skill_names", []) or []
        if item.get("skill_name"):
            names = list(names) + [item["skill_name"]]
        for name in names:
            if _contains_skill_term(requirement_text, name):
                matching_technology_items.append(item)
                if name not in matching_names:
                    matching_names.append(name)
                break

    project_technology_items = [
        item for item in matching_technology_items
        if item.get("type") == "project_technology"
    ]
    skill_list_items = [
        item for item in matching_technology_items
        if item.get("type") in {"technical_skill", "domain_knowledge", "tool"}
    ]
    # A named skill can support a partial result even when the job describes it
    # as experience; it must never establish professional duration or depth alone.
    usable_technology_items = list(project_technology_items) + skill_list_items
    if usable_technology_items:
        evidence_ids = list(dict.fromkeys(item["id"] for item in usable_technology_items))
        names = ", ".join(matching_names[:4])
        if project_technology_items:
            explanation = (
                f"The CV lists {names} in project/tool evidence, but does not establish the "
                "requested duration or professional depth."
            )
        else:
            explanation = (
                f"The CV explicitly lists {names}, but the excerpt does not establish the "
                "requested proficiency or experience level."
            )
        return {
            "status": "partial",
            "score": 50,
            "evidence_ids": evidence_ids,
            "explanation": explanation,
        }

    project_descriptions = [
        item for item in candidates
        if _project_description_supports_requirement(requirement_text, item)
    ]
    if project_descriptions:
        return {
            "status": "partial",
            "score": 50,
            "evidence_ids": [item["id"] for item in project_descriptions],
            "explanation": (
                "The CV describes relevant software project work, but does not establish every "
                "part of the requested professional or Agile experience."
            ),
        }
    return None


