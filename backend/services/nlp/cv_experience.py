"""CV work-experience section recovery and responsibility normalization."""
from __future__ import annotations

from .core import *  # noqa: F401,F403

def _heading_kind(line: str) -> str | None:
    normalized = re.sub(r"[^a-z ]", "", line.casefold()).strip()
    normalized = re.sub(r"\s+", " ", normalized)
    if normalized in _EXPERIENCE_HEADINGS:
        return "experience"
    if normalized in _NON_EXPERIENCE_HEADINGS:
        return normalized
    return None


_BULLET_PREFIX_PATTERN = re.compile(r"^\s*(?:[•◦▪●‣⁃*]\s*|[-–—]\s+)")
_RESPONSIBILITY_START_PATTERN = re.compile(
    r"^(?:assist(?:ed|ing)?|advis(?:e|ed|ing)|answer(?:ed|ing)?|analy[sz](?:e|ed|ing)|"
    r"build(?:ing)?|built|collaborat(?:e|ed|ing)|communicat(?:e|ed|ing)|conduct(?:ed|ing)?|"
    r"configur(?:e|ed|ing)|coordinat(?:e|ed|ing)|creat(?:e|ed|ing)|debug(?:ged|ging)?|"
    r"deliver(?:ed|ing)|design(?:ed|ing)|develop(?:ed|ing)|diagnos(?:e|ed|ing)|"
    r"document(?:ed|ing)|execut(?:e|ed|ing)|facilitat(?:e|ed|ing)|handl(?:e|ed|ing)|"
    r"help(?:ed|ing)?|identif(?:y|ied|ying)|implement(?:ed|ing)|improv(?:e|ed|ing)|"
    r"instruct(?:ed|ing)|investigat(?:e|ed|ing)|led|maintain(?:ed|ing)|manag(?:e|ed|ing)|"
    r"monitor(?:ed|ing)|negotiat(?:e|ed|ing)|operat(?:e|ed|ing)|organiz(?:e|ed|ing)|"
    r"participat(?:e|ed|ing)|perform(?:ed|ing)|prepar(?:e|ed|ing)|present(?:ed|ing)|"
    r"process(?:ed|ing)|provid(?:e|ed|ing)|recommend(?:ed|ing)|resolv(?:e|ed|ing)|"
    r"respond(?:ed|ing)|review(?:ed|ing)|schedul(?:e|ed|ing)|support(?:ed|ing)|"
    r"teach(?:ing|es|ed)?|taught|test(?:ed|ing)|train(?:ed|ing)|troubleshoot(?:ed|ing)?|"
    r"work(?:ed|ing)?|contribut(?:e|ed|ing)|ensur(?:e|ed|ing)|guid(?:e|ed|ing)|"
    r"explain(?:ed|ing)|demonstrat(?:e|ed|ing)|achiev(?:e|ed|ing)|met|wrote|made|held|kept|"
    r"gave|found|ran|took|sent|spoke|used|increas(?:e|ed|ing)|decreas(?:e|ed|ing)|"
    r"reduc(?:e|ed|ing)|responsible\s+for|in\s+charge\s+of)\b",
    re.IGNORECASE,
)


_RESPONSIBILITY_LABELS = {
    "responsibilities", "key responsibilities", "main responsibilities",
    "duties", "key duties", "achievements", "key achievements",
}


def _strip_bullet_prefix(line: str) -> str:
    return _BULLET_PREFIX_PATTERN.sub("", line).strip()


def _looks_like_organization_line(line: str) -> bool:
    """Recognize a short, non-sentence employer line without using employer names."""
    if _BULLET_PREFIX_PATTERN.match(line):
        return False
    candidate = _strip_bullet_prefix(line)
    if (
        not candidate
        or len(candidate) > 100
        or len(candidate.split()) > 8
        or _DATE_RANGE_PATTERN.search(candidate)
        or _heading_kind(candidate) is not None
        or re.search(r"[.!?;:]$", candidate)
        or _RESPONSIBILITY_START_PATTERN.match(candidate)
    ):
        return False
    return _normalized_for_grounding(candidate) not in _RESPONSIBILITY_LABELS


def _extract_responsibilities(
    lines: list[str],
    date_index: int,
    end_index: int,
    organization_index: int | None,
) -> list[str]:
    """Extract source-grounded responsibility lines belonging to one dated role."""
    responsibilities: list[str] = []
    for line_index in range(date_index + 1, end_index):
        if line_index == organization_index:
            continue

        raw_line = lines[line_index]
        responsibility = _strip_bullet_prefix(raw_line)
        if (
            not responsibility
            or _DATE_RANGE_PATTERN.search(responsibility)
            or _heading_kind(responsibility) is not None
            or _normalized_for_grounding(responsibility) in _RESPONSIBILITY_LABELS
        ):
            continue

        is_bullet = bool(_BULLET_PREFIX_PATTERN.match(raw_line))
        starts_new_duty = bool(_RESPONSIBILITY_START_PATTERN.match(responsibility))
        previous_line_ends_sentence = bool(
            responsibilities
            and re.search(r"[.!?]\s*$", responsibilities[-1])
        )
        if is_bullet or not responsibilities or (starts_new_duty and previous_line_ends_sentence):
            responsibilities.append(responsibility)
        else:
            # PDF extraction frequently wraps a single bullet onto another line.
            # A lower-case participle such as "implementing" is usually a
            # continuation, not a separate responsibility. Join it to the
            # preceding bullet unless the previous line already ended a sentence.
            responsibilities[-1] = f"{responsibilities[-1]} {responsibility}".strip()

    deduplicated: list[str] = []
    seen: set[str] = set()
    for item in responsibilities:
        key = _normalized_for_grounding(item)
        if key and key not in seen:
            deduplicated.append(item)
            seen.add(key)
    return deduplicated


def _recover_experience_from_source(source: str) -> list[dict]:
    """Recover dated roles and their employers/duties from the original CV text.

    A date line can contain the role, have the role immediately above it, or
    have the employer immediately below it. Duties are captured until the next
    dated role or recognized section heading, rather than an arbitrary line limit.
    """
    lines = [line.strip() for line in source.splitlines() if line.strip()]
    recovered: list[dict] = []
    seen: set[str] = set()
    section: str | None = None

    for index, line in enumerate(lines):
        heading = _heading_kind(line)
        if heading is not None:
            section = heading
            continue

        date_match = _DATE_RANGE_PATTERN.search(line)
        if not date_match or section not in {None, "experience"}:
            continue

        prefix = line[:date_match.start()].strip(" \t:|,;•·-–—")
        role = ""
        organization = ""
        organization_index: int | None = None
        start_index = index

        if prefix:
            # Common layout: "Role Sep 2025 – present", sometimes with "— Employer".
            parts = re.split(
                r"\s+(?:\||—|–|-|at)\s+",
                _strip_bullet_prefix(prefix),
                maxsplit=1,
                flags=re.IGNORECASE,
            )
            role = _strip_bullet_prefix(parts[0]).strip(" •·-–—|")
            if len(parts) > 1:
                organization = _strip_bullet_prefix(parts[1]).strip(" •·-–—|")
        else:
            # Alternate layout: "Role / Employer / Date" on separate lines.
            previous: list[str] = []
            cursor = index - 1
            while cursor >= 0 and len(previous) < 2:
                if _heading_kind(lines[cursor]) is not None or _DATE_RANGE_PATTERN.search(lines[cursor]):
                    break
                previous.insert(0, lines[cursor])
                cursor -= 1

            if len(previous) >= 2 and _looks_like_organization_line(previous[-1]):
                role = _strip_bullet_prefix(previous[-2]).strip(" •·-–—|")
                organization = _strip_bullet_prefix(previous[-1]).strip(" •·-–—|")
                organization_index = index - 1
                start_index = index - 2
            elif previous:
                role = _strip_bullet_prefix(previous[-1]).strip(" •·-–—|")
                start_index = index - 1

        # Common layout in this CV: role/date on one line, employer on the next.
        if (
            not organization
            and index + 1 < len(lines)
            and _looks_like_organization_line(lines[index + 1])
        ):
            organization = _strip_bullet_prefix(lines[index + 1])
            organization_index = index + 1

        if not role or len(role) > 100:
            continue

        role_normalized = _normalized_for_grounding(role)
        if any(
            term in role_normalized
            for term in ("bachelor", "master", "degree", "faculty", "university", "college")
        ):
            continue

        # Keep the full role block. Explicit section headings (including Technologies)
        # and the next dated role are hard boundaries, so unrelated sections cannot leak in.
        end_index = len(lines)
        for cursor in range(index + 1, len(lines)):
            if _DATE_RANGE_PATTERN.search(lines[cursor]) or _heading_kind(lines[cursor]) is not None:
                end_index = cursor
                break

        responsibilities = _extract_responsibilities(
            lines,
            date_index=index,
            end_index=end_index,
            organization_index=organization_index,
        )
        evidence = "\n".join(lines[start_index:end_index]).strip()
        if not evidence or not _quote_is_in_source(evidence, source):
            evidence = line

        key = _normalized_for_grounding(
            f"{role} {organization} {line[date_match.start():date_match.end()]}"
        )
        if key in seen:
            continue

        recovered.append({
            "role": role,
            "organization": organization,
            "dates": date_match.group(0),
            "responsibilities": responsibilities,
            "evidence": evidence,
        })
        seen.add(key)

    return recovered


def _deduplicate_responsibility_fragments(responsibilities: list[str]) -> list[str]:
    """Drop short extracted fragments when a longer source-grounded duty contains them.

    PDF extraction and LLM structuring can produce both a complete bullet and one or
    more repeated fragments of that same bullet. Keep the most informative verbatim
    source sentence rather than counting fragments as separate duties.
    """
    cleaned = []
    for value in responsibilities:
        if not isinstance(value, str):
            continue
        value = re.sub(r"\s+", " ", value).strip()
        if value and _normalized_for_grounding(value):
            cleaned.append(value)

    kept = []
    normalized = [_normalized_for_grounding(value) for value in cleaned]
    for index, value in enumerate(cleaned):
        key = normalized[index]
        if any(
            index != other_index
            and key != other_key
            and len(key) >= 12
            and key in other_key
            for other_index, other_key in enumerate(normalized)
        ):
            continue
        if key not in {_normalized_for_grounding(item) for item in kept}:
            kept.append(value)
    return kept


def _experience_date_key(value: str) -> str:
    """Normalize month abbreviations so LLM and source-parsed dates can be paired."""
    normalized = (value or "").casefold()
    month_aliases = (
        ("january", "jan"), ("jan", "jan"),
        ("february", "feb"), ("feb", "feb"),
        ("march", "mar"), ("mar", "mar"),
        ("april", "apr"), ("apr", "apr"),
        ("may", "may"),
        ("june", "jun"), ("jun", "jun"),
        ("july", "jul"), ("jul", "jul"),
        ("august", "aug"), ("aug", "aug"),
        ("september", "sep"), ("sept", "sep"), ("sep", "sep"),
        ("october", "oct"), ("oct", "oct"),
        ("november", "nov"), ("nov", "nov"),
        ("december", "dec"), ("dec", "dec"),
    )
    for alias, canonical in month_aliases:
        normalized = re.sub(rf"\b{alias}\b", canonical, normalized)
    normalized = re.sub(r"\b(current|now)\b", "present", normalized)
    return _normalized_for_grounding(normalized)


def _same_experience_entry(existing: dict, recovered: dict) -> bool:
    """Match the same role without collapsing distinct employers or date ranges."""
    existing_role = _normalized_for_grounding(existing.get("role", ""))
    recovered_role = _normalized_for_grounding(recovered.get("role", ""))
    if not existing_role or not recovered_role:
        return False
    if existing_role != recovered_role and not (
        existing_role in recovered_role or recovered_role in existing_role
    ):
        return False

    existing_org = _normalized_for_grounding(existing.get("organization", ""))
    recovered_org = _normalized_for_grounding(recovered.get("organization", ""))
    existing_evidence = existing.get("evidence", "") or ""
    existing_org_is_local = bool(
        existing_org and _quote_is_in_source(existing.get("organization", ""), existing_evidence)
    )
    if existing_org_is_local and recovered_org and existing_org != recovered_org:
        return False

    existing_dates = _experience_date_key(existing.get("dates", ""))
    recovered_dates = _experience_date_key(recovered.get("dates", ""))
    if existing_dates and recovered_dates and existing_dates != recovered_dates:
        return False
    return True


def _merge_source_grounded_fallbacks(
    source: str,
    skills: list[dict],
    experience: list[dict],
) -> tuple[list[dict], list[dict]]:
    """Fill omissions and enrich existing roles from deterministic source parsing."""
    merged_skills = list(skills)
    skill_names = {
        _skill_name_key(item.get("name", ""))
        for item in merged_skills
    }
    skill_names.discard("")
    for item in _recover_skills_from_source(source):
        key = _skill_name_key(item["name"])
        if key not in skill_names:
            merged_skills.append(item)
            skill_names.add(key)

    merged_experience = [dict(item) for item in experience]
    for item in merged_experience:
        valid_responsibilities = [
            value.strip()
            for value in item.get("responsibilities", []) or []
            if isinstance(value, str) and value.strip() and _quote_is_in_source(value, source)
        ]
        item["responsibilities"] = valid_responsibilities

    for recovered in _recover_experience_from_source(source):
        existing = next(
            (item for item in merged_experience if _same_experience_entry(item, recovered)),
            None,
        )
        if existing is None:
            merged_experience.append(recovered)
            continue

        # A field must appear in this role's own source block, not merely somewhere
        # else in the resume. This prevents an employer from another section/role
        # being attached to the current experience record.
        recovered_block = recovered.get("evidence", "") or ""
        if (
            not existing.get("role")
            or not _quote_is_in_source(existing["role"], recovered_block)
        ):
            existing["role"] = recovered["role"]
        if (
            not existing.get("organization")
            or not _quote_is_in_source(existing["organization"], recovered_block)
        ):
            existing["organization"] = recovered["organization"]
        if (
            not existing.get("dates")
            or not _quote_is_in_source(existing["dates"], recovered_block)
        ):
            existing["dates"] = recovered["dates"]

        responsibilities = list(existing.get("responsibilities", []) or [])
        responsibility_keys = {
            _normalized_for_grounding(value) for value in responsibilities
        }
        for responsibility in recovered.get("responsibilities", []):
            key = _normalized_for_grounding(responsibility)
            if key and key not in responsibility_keys and _quote_is_in_source(responsibility, source):
                responsibilities.append(responsibility)
                responsibility_keys.add(key)
        existing["responsibilities"] = _deduplicate_responsibility_fragments(responsibilities)

        # Use the parser's bounded, verbatim role block. It restores the employer
        # and responsibilities while stopping before the next role/section heading.
        if recovered.get("evidence") and _quote_is_in_source(recovered["evidence"], source):
            existing["evidence"] = recovered["evidence"]

    return merged_skills, merged_experience




