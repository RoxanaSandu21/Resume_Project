"""CV evidence construction, semantic retrieval, and deterministic support rules."""
from __future__ import annotations

from .core import *  # noqa: F401,F403

def _chunk_raw_resume_text(text: str, max_chars: int = 420) -> list[str]:
    """Return focused lines plus overlapping windows that preserve nearby context.

    Single lines keep retrieval precise. Overlapping windows retain role titles,
    employers, dates, and adjacent responsibility bullets so that a heading such as
    "Business Sales Advisor" is not detached from the work described below it.
    """
    lines: list[str] = []
    for raw_line in _compact_text(text).splitlines():
        line = raw_line.strip()
        if not line:
            continue

        remaining = line
        while len(remaining) > max_chars:
            split_at = remaining.rfind(" ", 0, max_chars)
            if split_at <= 0:
                split_at = max_chars
            piece = remaining[:split_at].strip()
            if piece:
                lines.append(piece)
            remaining = remaining[split_at:].strip()
        if remaining:
            lines.append(remaining)

    chunks = list(lines)

    # Add overlapping multi-line windows to preserve role/heading context.
    start = 0
    while start < len(lines):
        window: list[str] = []
        end = start
        while end < len(lines):
            candidate = "\n".join(window + [lines[end]])
            if window and len(candidate) > max_chars:
                break
            window.append(lines[end])
            end += 1

        if len(window) > 1:
            chunks.append("\n".join(window))

        if end >= len(lines):
            break
        start = max(start + 1, end - 2)

    return chunks


_ENGLISH_FUNCTION_WORDS = frozenset({
    "the", "and", "of", "to", "for", "with", "from", "that", "this", "which",
    "who", "where", "when", "while", "although", "because", "is", "are", "was",
    "were", "be", "been", "have", "has", "had", "will", "can", "do", "does",
    "did", "not", "into", "through", "during", "between", "within", "without",
    "a", "i", "in", "my", "our", "their", "they", "we", "you", "it", "its", "these", "those", "also",
    "by", "on", "at", "an", "or", "but", "if", "than", "then", "there", "about",
    "across", "over", "under", "as", "your", "how", "more", "such", "each",
})


_ENGLISH_DISTINCTIVE_WORDS = frozenset({
    "the", "and", "with", "from", "that", "this", "which", "who", "where", "when",
    "while", "although", "because", "was", "were", "been", "have", "has", "had",
    "their", "they", "we", "you", "these", "those", "there", "about", "across",
    "without", "through", "during", "between", "within", "our",
})


def _looks_like_english_resume(text: str) -> bool:
    """Detect natural English across the full CV, for written-use evidence only.

    PDF text extraction may split sentences into short lines or columns. Evaluate
    the full text instead of requiring one individual 420-character chunk to
    contain a high proportion of English function words. This can only support a
    partial written-English signal, never spoken proficiency or an excellent level.
    """
    words = re.findall(r"\b[a-z]+\b", text.casefold())
    if len(words) < 35:
        return False

    common_words = [word for word in words if word in _ENGLISH_FUNCTION_WORDS]
    distinctive_words = {word for word in words if word in _ENGLISH_DISTINCTIVE_WORDS}
    return (
        len(common_words) >= 6
        and len(common_words) / len(words) >= 0.04
        and len(distinctive_words) >= 2
    )


def _find_english_writing_sample(text: str) -> str:
    """Return a verbatim English CV excerpt, even when PDF layout split sentences."""
    chunks = _chunk_raw_resume_text(text)
    candidates = []
    for chunk in chunks:
        words = re.findall(r"\b[a-z]+\b", chunk.casefold())
        common_words = sum(word in _ENGLISH_FUNCTION_WORDS for word in words)
        distinctive_words = {
            word for word in words if word in _ENGLISH_DISTINCTIVE_WORDS
        }
        if len(words) >= 8 and common_words >= 2 and common_words / len(words) >= 0.04:
            candidates.append((common_words, len(words), len(distinctive_words), len(chunk), chunk))

    if candidates:
        return max(candidates, key=lambda item: (item[0], item[1], item[2], item[3]))[4]

    # The overall CV has passed the English-language check. When PDF line breaks
    # prevent any one window meeting the local threshold, keep the longest exact
    # source window instead of silently dropping written-language evidence.
    fallback = [
        (len(re.findall(r"\b[a-z]+\b", chunk.casefold())), len(chunk), chunk)
        for chunk in chunks
    ]
    fallback = [item for item in fallback if item[0] >= 8]
    return max(fallback, key=lambda item: (item[0], item[1]))[2] if fallback else ""


def _build_cv_evidence(cv_data: dict, cv_text: str = "") -> list[dict]:
    """Build evidence from structured extraction and the original resume text."""
    evidence_items: list[dict] = []

    for skill in cv_data.get("skills", []):
        quote = (skill.get("evidence") or "").strip()
        name = (skill.get("name") or "").strip()
        if quote:
            evidence_items.append({
                "id": f"E{len(evidence_items) + 1}",
                "type": skill.get("category", "skill"),
                "label": name or "Resume skill evidence",
                "text": f"{name}. {quote}" if name else quote,
                "quote": quote,
                "skill_names": [name] if name else [],
            })

    for experience in cv_data.get("experience", []):
        quote = (experience.get("evidence") or "").strip()
        role = (experience.get("role") or "").strip()
        organization = (experience.get("organization") or "").strip()
        label = " — ".join(value for value in (role, organization) if value)
        if quote:
            evidence_items.append({
                "id": f"E{len(evidence_items) + 1}",
                "type": "experience",
                "label": label or "Resume experience evidence",
                "text": f"{label}. {quote}" if label else quote,
                "quote": quote,
            })

        for responsibility in experience.get("responsibilities", []) or []:
            responsibility_quote = (responsibility or "").strip()
            if (
                not responsibility_quote
                or (cv_text and not _quote_is_in_source(responsibility_quote, cv_text))
            ):
                continue
            responsibility_label = f"{label} | Responsibility" if label else "Role responsibility"
            evidence_items.append({
                "id": f"E{len(evidence_items) + 1}",
                "type": "experience_responsibility",
                "label": responsibility_label,
                "text": f"{responsibility_label}. {responsibility_quote}",
                "quote": responsibility_quote,
            })

    for project in cv_data.get("projects", []):
        project_name = (project.get("name") or "").strip()
        project_evidence = (project.get("evidence") or "").strip()
        project_label = f"{project_name} | Project" if project_name else "Resume project evidence"
        if not project_name or not project_evidence:
            continue

        for description in project.get("description", []) or []:
            description_quote = (description or "").strip()
            if (
                not description_quote
                or (cv_text and not _quote_is_in_source(description_quote, cv_text))
                or not _quote_is_in_source(description_quote, project_evidence)
            ):
                continue
            evidence_items.append({
                "id": f"E{len(evidence_items) + 1}",
                "type": "project_description",
                "label": project_label,
                "text": f"{project_name}. {description_quote}",
                "quote": description_quote,
            })

        technology_line = _find_project_technology_quote(project_evidence)
        technologies = [
            value.strip()
            for value in project.get("technologies", []) or []
            if isinstance(value, str) and value.strip()
        ]
        if technology_line and technologies and (
            not cv_text or _quote_is_in_source(technology_line, cv_text)
        ):
            evidence_items.append({
                "id": f"E{len(evidence_items) + 1}",
                "type": "project_technology",
                "label": f"{project_label} | Technologies used",
                "text": f"{project_name}. {technology_line}",
                "quote": technology_line,
                "skill_names": technologies,
            })

    for field, kind, label_key in (
        ("education", "education", "qualification"),
        ("certifications", "certification", "name"),
        ("languages", "language", "name"),
    ):
        for item in cv_data.get(field, []):
            quote = (item.get("evidence") or "").strip()
            if quote:
                label = (item.get(label_key) or "").strip()
                evidence_items.append({
                    "id": f"E{len(evidence_items) + 1}",
                    "type": kind,
                    "label": label or f"Resume {kind} evidence",
                    "text": f"{label}. {quote}" if label else quote,
                    "quote": quote,
                })

    # Critical fallback: matching must not lose information just because the LLM
    # omitted or misclassified a skill/experience during structured extraction.
    for chunk in _chunk_raw_resume_text(cv_text):
        evidence_items.append({
            "id": f"E{len(evidence_items) + 1}",
            "type": "resume_text",
            "label": "Original resume excerpt",
            "text": chunk,
            "quote": chunk,
        })

    # A CV written in English is evidence of written use, not proof of spoken
    # proficiency. Keep one exact source excerpt so the assessor can award only
    # a partial written-language signal when no explicit level is listed.
    if _looks_like_english_resume(cv_text):
        writing_sample = _find_english_writing_sample(cv_text)
        if writing_sample:
            evidence_items.append({
                "id": f"E{len(evidence_items) + 1}",
                "type": "language_context",
                "label": "English-language resume excerpt (written-use evidence)",
                "text": writing_sample,
                "quote": writing_sample,
            })

    # Deduplicate repeated quotes while keeping stable evidence IDs. A generated
    # language-context item often duplicates an original resume chunk by design;
    # retain its semantic marker on the existing source-grounded item instead of
    # silently deleting the only indication that the CV provides written-English evidence.
    deduplicated = []
    seen_quotes: dict[str, dict] = {}
    for item in evidence_items:
        key = _normalized_for_grounding(item["quote"])
        if not key:
            continue

        existing = seen_quotes.get(key)
        if existing is not None:
            if item.get("skill_names"):
                names = list(existing.get("skill_names", []) or [])
                seen_names = {_skill_name_key(name) for name in names}
                for name in item["skill_names"]:
                    normalized_name = _skill_name_key(name)
                    if normalized_name and normalized_name not in seen_names:
                        names.append(name)
                        seen_names.add(normalized_name)
                existing["skill_names"] = names
            if item.get("type") == "language_context":
                existing["is_english_writing_sample"] = True
                existing["language_context_label"] = item.get("label", "")
            continue

        if item.get("type") == "language_context":
            item["is_english_writing_sample"] = True
            item["language_context_label"] = item.get("label", "")
        item["id"] = f"E{len(deduplicated) + 1}"
        deduplicated.append(item)
        seen_quotes[key] = item
    return deduplicated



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