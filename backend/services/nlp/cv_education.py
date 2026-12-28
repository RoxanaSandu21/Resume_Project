"""Education-entry recovery and source-grounded merging."""
from __future__ import annotations

from .core import *  # noqa: F401,F403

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