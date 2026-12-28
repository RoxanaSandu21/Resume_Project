"""Construction of source-grounded evidence items from extracted CV content."""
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


