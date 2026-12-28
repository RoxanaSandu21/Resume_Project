"""CV skill extraction, evidence repair, and skill-name normalization."""
from __future__ import annotations

from .core import *  # noqa: F401,F403

_SKILL_SECTION_PATTERN = re.compile(
    r"^\s*(?P<header>programming languages?|languages?|frameworks?(?:\s*&\s*libraries)?|"
    r"libraries|databases?|tools|technical skills?|skills?)\s*[:\-]\s*(?P<items>.+)$",
    re.IGNORECASE,
)
_EXPERIENCE_HEADINGS = {
    "experience", "work experience", "professional experience", "employment history",
    "work history", "career history", "professional background",
}
_NON_EXPERIENCE_HEADINGS = {
    "education", "education history", "academic background", "skills", "technical skills",
    "core skills", "languages", "certifications", "certificates", "projects", "interests",
    "technologies", "technology", "technology stack", "technical stack",
    "tools and technologies", "tools technologies",
    "summary", "profile", "professional summary",
}

_DATE_POINT = (
    r"(?:"
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
    r"\.?\s+\d{4}"
    r"|\d{1,2}[./-]\d{4}"
    r"|\b(?:19|20)\d{2}\b"
    r")"
)
_DATE_RANGE_PATTERN = re.compile(
    rf"(?<!\w){_DATE_POINT}\s*(?:[-–—]|\bto\b)\s*"
    rf"(?:{_DATE_POINT}|\b(?:present|current|now)\b)",
    re.IGNORECASE,
)
_BROAD_SKILL_LABELS = {
    "programming languages", "languages", "frameworks", "frameworks libraries",
    "libraries", "databases", "tools", "skills", "technical skills",
}


def _skill_name_key(name: str) -> str:
    """Case-insensitive key that preserves meaningful punctuation such as C vs C++."""
    return re.sub(r"\s+", " ", (name or "").casefold()).strip()


def _recover_skills_from_source(source: str) -> list[dict]:
    """Recover named skills from explicit, source-grounded CV skill-list lines.

    This fallback handles a common structured-extraction failure: the LLM returns
    an empty list or a category heading instead of the named items after it.
    Every recovered skill points to the exact line where it appears.
    """
    recovered: list[dict] = []
    seen: set[str] = set()

    for raw_line in source.splitlines():
        line = raw_line.strip()
        match = _SKILL_SECTION_PATTERN.match(line)
        if not match:
            continue

        header = match.group("header").casefold()
        category = "tool" if "tool" in header else "technical_skill"
        values = re.split(r"\s*[,;|•·]\s*", match.group("items"))
        for value in values:
            name = re.sub(r"^[\s•·\-–—]+|[\s•·\-–—]+$", "", value).strip()
            name = re.sub(r"\s+(?:and)\s+", " ", name, flags=re.IGNORECASE).strip()
            if not name or len(name) > 60:
                continue
            normalized = _skill_name_key(name)
            if not normalized or _normalized_for_grounding(name) in _BROAD_SKILL_LABELS or normalized in seen:
                continue
            # Do not add an entire prose sentence as one skill.
            if len(name.split()) > 5:
                continue
            recovered.append({
                "name": name,
                "category": category,
                "evidence": line,
            })
            seen.add(normalized)

    return recovered


def _skill_name_appears_in_text(text: str, skill_name: str) -> bool:
    """Check that a named skill is actually present in its own evidence quote."""
    name = (skill_name or "").strip()
    if not name:
        return False
    escaped = re.escape(name)
    escaped = re.sub(r"\\s+", lambda _: r"\s+", escaped)
    pattern = rf"(?<![A-Za-z0-9_+#.]){escaped}(?![A-Za-z0-9_+#.])"
    return bool(re.search(pattern, text or "", re.IGNORECASE))


def _repair_skill_evidence(source: str, skills: list[dict]) -> list[dict]:
    """Attach each extracted skill to a source line that actually names it."""
    source_lines = [line.strip() for line in source.splitlines() if line.strip()]
    indexed_lines = []
    section = None
    for line in source_lines:
        heading = _heading_kind(line)
        if heading is not None:
            section = heading
        indexed_lines.append((line, section))

    repaired = []
    seen = set()
    for raw in skills:
        item = dict(raw)
        name = (item.get("name") or "").strip()
        key = _skill_name_key(name)
        if not key or key in seen:
            continue
        evidence = (item.get("evidence") or "").strip()
        if not _quote_is_in_source(evidence, source) or not _skill_name_appears_in_text(evidence, name):
            matches = [
                line for line, line_section in indexed_lines
                if line_section in {"skills", "technical skills", "core skills"}
                and _skill_name_appears_in_text(line, name)
            ]
            if not matches:
                matches = [
                    line for line, _ in indexed_lines
                    if _skill_name_appears_in_text(line, name)
                ]
            if not matches:
                continue
            evidence = matches[0]
        item["evidence"] = evidence
        repaired.append(item)
        seen.add(key)
    return repaired

