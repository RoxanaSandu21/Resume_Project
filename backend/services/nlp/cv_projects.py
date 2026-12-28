"""Project-description and project-technology recovery from CV source text."""
from __future__ import annotations

from .core import *  # noqa: F401,F403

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

