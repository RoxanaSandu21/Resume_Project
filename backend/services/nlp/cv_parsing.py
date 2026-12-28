"""Deterministic recovery and normalization of CV sections."""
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





_PROJECT_TOOLS_PATTERN = re.compile(
    r"^(?:tools(?:\s*(?:used|&\s*technologies|and\s+technologies))?|technologies|technology\s+stack|tech\s+stack)\s*:\s*(?P<items>.*)$",
    re.IGNORECASE,
)
_PROJECT_TECHNOLOGY_LABEL_PATTERN = re.compile(
    r"\b(?:tools\s*(?:used|&\s*technologies|and\s+technologies)?|technologies|technology\s+stack|tech\s+stack)\s*:\s*",
    re.IGNORECASE,
)


def _split_project_technology_values(value: str) -> list[str]:
    """Split an explicitly labeled technology list without guessing from prose."""
    cleaned = re.sub(r"\s+", " ", (value or "")).strip().strip(" .;")
    if not cleaned or len(cleaned) > 400:
        return []
    values = [
        item.strip(" \t.;•◦")
        for item in re.split(r"\s*[,;|•·]\s*", cleaned)
        if item.strip(" \t.;•◦")
    ]
    values = [item for item in values if len(item) <= 80 and len(item.split()) <= 8]
    return values[:20]


def _project_technology_values_from_line(line: str) -> list[str]:
    """Read technologies only when the source explicitly labels the list."""
    content = _strip_bullet_prefix(line)
    match = _PROJECT_TECHNOLOGY_LABEL_PATTERN.search(content)
    if not match:
        return []
    return _split_project_technology_values(content[match.end():])


def _find_project_technology_quote(project_evidence: str) -> str:
    """Return the exact source line that explicitly lists project technologies."""
    lines = (project_evidence or "").splitlines()
    for index, line in enumerate(lines):
        if _PROJECT_TECHNOLOGY_LABEL_PATTERN.search(_strip_bullet_prefix(line.strip())):
            return line.strip()
        if _heading_kind(line.strip()) == "technologies" and index + 1 < len(lines):
            return lines[index + 1].strip()
    return ""


def _recover_projects_from_source(source: str) -> list[dict]:
    """Recover named projects, exact descriptions, and all explicitly labeled tools."""
    lines = [line.strip() for line in source.splitlines() if line.strip()]
    recovered: list[dict] = []
    current: dict | None = None
    in_projects = False
    consumed_technology_lines: set[int] = set()

    def finish_current() -> None:
        nonlocal current
        if current is None:
            return
        evidence = "\n".join(current["lines"]).strip()
        if (
            current["name"]
            and evidence
            and (current["description"] or current["technologies"])
            and _quote_is_in_source(evidence, source)
        ):
            recovered.append({
                "name": current["name"],
                "description": current["description"],
                "technologies": current["technologies"],
                "evidence": evidence,
            })
        current = None

    for index, line in enumerate(lines):
        if index in consumed_technology_lines:
            continue

        heading = _heading_kind(line)
        if heading == "projects":
            finish_current()
            in_projects = True
            continue

        if (
            heading == "technologies"
            and in_projects
            and current is not None
            and index + 1 < len(lines)
        ):
            # Some CVs use a standalone Technologies subheading followed by a list.
            technology_line = lines[index + 1].strip()
            technology_values = _split_project_technology_values(technology_line)
            if (
                technology_values
                and len(technology_values) <= 15
                and len(technology_line) <= 180
                and not _BULLET_PREFIX_PATTERN.match(technology_line)
                and not re.search(r"[.!?]$", technology_line)
            ):
                current["lines"].extend([line, technology_line])
                consumed_technology_lines.add(index + 1)
                current["technologies"].extend(technology_values)
                current["last_was_tools"] = True
                continue

        if heading is not None and in_projects:
            finish_current()
            in_projects = False
            continue
        if not in_projects:
            continue

        content = _strip_bullet_prefix(line)
        is_bullet = bool(_BULLET_PREFIX_PATTERN.match(line))
        technology_match = _PROJECT_TECHNOLOGY_LABEL_PATTERN.search(content)
        technology_values = _project_technology_values_from_line(content)
        is_tools_line = bool(_PROJECT_TOOLS_PATTERN.match(content))

        # If a wrapped technology value ended in "/" or "-", consume the
        # next plain-text line before it can be mistaken for a new project title.
        if (
            not is_bullet
            and current is not None
            and current["last_was_tools"]
            and current["technologies"]
            and re.search(r"[/\\-]$", current["technologies"][-1].strip())
        ):
            current["lines"].append(line)
            continuation = content.strip(" \\t.;")
            if continuation:
                current["technologies"][-1] = (
                    f"{current['technologies'][-1].rstrip()}{continuation}"
                ).strip()
            current["last_was_tools"] = True
            continue

        if is_bullet or is_tools_line:
            if current is None:
                continue
            current["lines"].append(line)

            if technology_values:
                current["technologies"].extend(technology_values)
                # A bullet may contain a result sentence followed by an inline
                # "Technologies:" suffix. Keep the result as project description
                # and index the explicitly labeled tools as separate evidence.
                description_prefix = content[:technology_match.start()].strip() if technology_match else ""
                if description_prefix:
                    # Keep the narrative separate from the explicitly labeled
                    # technology list. Both remain grounded in the same source line,
                    # but they must produce distinct evidence quotes.
                    current["description"].append(description_prefix)
                current["last_was_tools"] = True
            else:
                if content:
                    current["description"].append(content)
                current["last_was_tools"] = False
            continue

        # A short heading followed by a bullet starts the next project.
        next_is_bullet = (
            index + 1 < len(lines)
            and bool(_BULLET_PREFIX_PATTERN.match(lines[index + 1]))
        )
        title_like = (
            next_is_bullet
            and len(content) <= 100
            and len(content.split()) <= 10
            and not re.search(r"[.!?;:]$", content)
            and not _RESPONSIBILITY_START_PATTERN.match(content)
        )
        if current is None or current["last_was_tools"] or title_like:
            finish_current()
            project_name = re.sub(
                r"\s+(?:github|demo)\s+\d+$",
                "",
                content,
                flags=re.IGNORECASE,
            ).strip()
            if project_name:
                current = {
                    "name": project_name,
                    "description": [],
                    "technologies": [],
                    "lines": [line],
                    "last_was_tools": False,
                }
            continue

        # A plain line following a bullet is usually a wrapped continuation.
        # It may, however, contain an explicitly labeled technology suffix when
        # PDF extraction wrapped the bullet before the word "Technologies:".
        current["lines"].append(line)
        technology_match = _PROJECT_TECHNOLOGY_LABEL_PATTERN.search(content)
        technology_values = _project_technology_values_from_line(content)

        if technology_values:
            current["technologies"].extend(technology_values)
            description_prefix = content[:technology_match.start()].strip() if technology_match else ""
            if description_prefix and current["description"]:
                current["description"][-1] = (
                    f"{current['description'][-1]} {description_prefix}"
                ).strip()
            elif description_prefix:
                current["description"].append(description_prefix)
            current["last_was_tools"] = True
            continue

        if current["description"]:
            current["description"][-1] = f"{current['description'][-1]} {content}".strip()
        current["last_was_tools"] = False

    finish_current()

    for project in recovered:
        unique = []
        seen = set()
        for technology in project["technologies"]:
            key = _skill_name_key(technology)
            if key and key not in seen:
                unique.append(technology)
                seen.add(key)
        project["technologies"] = unique
    return recovered


def _merge_source_grounded_projects(source: str, projects: list[dict]) -> list[dict]:
    """Keep only source-backed LLM projects, then fill omissions from the Projects parser."""
    merged: list[dict] = []

    for raw in projects:
        name = (raw.get("name") or "").strip()
        evidence = (raw.get("evidence") or "").strip()
        if (
            not name
            or not evidence
            or not _quote_is_in_source(evidence, source)
            or not _quote_is_in_source(name, evidence)
        ):
            continue
        descriptions = [
            value.strip()
            for value in raw.get("description", []) or []
            if isinstance(value, str)
            and value.strip()
            and _quote_is_in_source(value, source)
            and _quote_is_in_source(value, evidence)
        ]
        technologies = [
            value.strip()
            for value in raw.get("technologies", []) or []
            if isinstance(value, str)
            and value.strip()
            and _quote_is_in_source(value, source)
            and _quote_is_in_source(value, evidence)
        ]
        if not descriptions and not technologies:
            continue
        merged.append({
            "name": name,
            "description": descriptions,
            "technologies": technologies,
            "evidence": evidence,
        })

    for recovered in _recover_projects_from_source(source):
        key = _normalized_for_grounding(recovered["name"])
        existing = next(
            (
                item for item in merged
                if _normalized_for_grounding(item["name"]) == key
            ),
            None,
        )
        if existing is None:
            merged.append(recovered)
            continue
        for field in ("description", "technologies"):
            values = list(existing.get(field, []) or [])
            seen = {_normalized_for_grounding(value) for value in values}
            for value in recovered.get(field, []) or []:
                normalized = _normalized_for_grounding(value)
                if normalized and normalized not in seen:
                    values.append(value)
                    seen.add(normalized)
            existing[field] = values
        existing["evidence"] = recovered["evidence"]

    return merged


def _recover_education_from_source(source: str) -> list[dict]:
    """Recover dated education entries without inventing degree names."""
    lines = [line.strip() for line in source.splitlines() if line.strip()]
    recovered: list[dict] = []
    in_education = False

    for index, line in enumerate(lines):
        heading = _heading_kind(line)
        if heading == "education":
            in_education = True
            continue
        if heading is not None and in_education:
            in_education = False
            continue
        if not in_education:
            continue

        date_match = _DATE_RANGE_PATTERN.search(line)
        if not date_match:
            continue
        qualification = line[:date_match.start()].strip(" \t:|,;•·-–—")
        if not qualification:
            continue

        institution = ""
        if index + 1 < len(lines):
            next_line = lines[index + 1]
            if (
                not _DATE_RANGE_PATTERN.search(next_line)
                and _heading_kind(next_line) is None
                and _looks_like_organization_line(next_line)
            ):
                institution = next_line
        evidence = "\n".join(value for value in (line, institution) if value).strip()
        recovered.append({
            "qualification": qualification,
            "institution": institution,
            "dates": date_match.group(0),
            "evidence": evidence,
        })
    return recovered


def _merge_source_grounded_education(source: str, education: list[dict]) -> list[dict]:
    """Reject fabricated education labels and restore the actual source line for each study entry."""
    merged: list[dict] = []
    for raw in education:
        evidence = (raw.get("evidence") or "").strip()
        if not evidence or not _quote_is_in_source(evidence, source):
            continue
        item = dict(raw)
        for field in ("qualification", "institution", "dates"):
            value = (item.get(field) or "").strip()
            if value and not _quote_is_in_source(value, evidence):
                item[field] = ""
        if item.get("qualification") or item.get("institution"):
            merged.append(item)

    for recovered in _recover_education_from_source(source):
        recovered_dates = _normalized_for_grounding(recovered["dates"])
        existing = next(
            (
                item for item in merged
                if recovered_dates
                and _normalized_for_grounding(item.get("dates", "")) == recovered_dates
            ),
            None,
        )
        if existing is None:
            merged.append(recovered)
            continue
        for field in ("qualification", "institution", "dates"):
            if recovered.get(field):
                existing[field] = recovered[field]
        existing["evidence"] = recovered["evidence"]
    return merged