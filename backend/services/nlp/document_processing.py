"""PDF extraction, OCR fallbacks, and source-text preparation."""
from __future__ import annotations

from .core import *  # noqa: F401,F403

def _join_hyphenated_project_title_wraps(text: str) -> str:
    """Join a project title split across PDF lines at a hyphenated word.

    This only joins a non-bullet line ending in a hyphen to a lowercase
    continuation when the joined line is immediately followed by a project
    description bullet. That keeps ordinary wrapped descriptions untouched.
    """
    lines = text.splitlines()
    restored: list[str] = []
    in_projects = False
    index = 0

    while index < len(lines):
        raw_line = lines[index]
        line = raw_line.strip()
        heading = _heading_kind(line)

        if heading == "projects":
            in_projects = True
            restored.append(raw_line)
            index += 1
            continue

        if heading is not None and heading != "technologies" and in_projects:
            in_projects = False

        if in_projects and line and not _BULLET_PREFIX_PATTERN.match(line):
            continuation_index = index + 1
            while (
                continuation_index < len(lines)
                and not lines[continuation_index].strip()
            ):
                continuation_index += 1

            following_index = continuation_index + 1
            while (
                following_index < len(lines)
                and not lines[following_index].strip()
            ):
                following_index += 1

            if continuation_index < len(lines) and following_index < len(lines):
                continuation = lines[continuation_index].strip()
                following = lines[following_index].strip()
                ends_with_hyphen = bool(
                    re.search(r"[A-Za-z]{2,}[-\u00ad\u2010\u2011]\s*$", line)
                )
                starts_with_lowercase = bool(re.match(r"^[a-z]", continuation))
                continuation_is_not_heading = _heading_kind(continuation) is None
                followed_by_project_bullet = bool(
                    _BULLET_PREFIX_PATTERN.match(following)
                )

                if (
                    ends_with_hyphen
                    and starts_with_lowercase
                    and continuation_is_not_heading
                    and followed_by_project_bullet
                    and not _BULLET_PREFIX_PATTERN.match(continuation)
                ):
                    joined = re.sub(
                        r"[-\u00ad\u2010\u2011]\s*$",
                        "",
                        raw_line.rstrip(),
                    ) + continuation
                    restored.append(joined)
                    index = continuation_index + 1
                    continue

        restored.append(raw_line)
        index += 1

    return "\n".join(restored)


def _suspected_truncated_project_titles(text: str) -> list[str]:
    """Find suspicious project-heading fragments without trying to guess their prefix."""
    in_projects = False
    suspicious = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        heading = _heading_kind(line)
        if heading == "projects":
            in_projects = True
            continue
        if heading is not None and heading != "technologies" and in_projects:
            in_projects = False
            continue
        if not in_projects or not line or _BULLET_PREFIX_PATTERN.match(line):
            continue

        words = line.split()
        if (
            len(words) >= 2
            and len(line) <= 110
            and re.fullmatch(r"[a-z]{2,4}", words[0])
            and words[1][:1].isupper()
            and not re.search(r"[.!?;:]$", line)
        ):
            suspicious.append(line)
    return suspicious


def _restore_truncated_project_titles_from_ocr(
    text: str,
    ocr_text: str,
    suspected_fragments: list[str] | None = None,
) -> str:
    """Replace a short lowercase title fragment only when OCR supplies one unique full line.

    The restored prefix must come from the PDF's OCR text; the function never
    invents or completes a title from context alone. Callers that scan a whole
    multi-page document may pass the page's already-identified project fragments.
    """
    suspicious = (
        suspected_fragments
        if suspected_fragments is not None
        else _suspected_truncated_project_titles(text)
    )
    if not ocr_text:
        return text

    # Narrow fallback for short lowercase prefixes lost at the start of a
    # project heading. OCR must provide one unique line whose remaining words
    # exactly match the extracted suffix; no title is guessed.
    if not suspicious:
        in_projects = False
        for raw_line in text.splitlines():
            line = raw_line.strip()
            heading = _heading_kind(line)
            if heading == "projects":
                in_projects = True
                continue
            if heading is not None and heading != "technologies" and in_projects:
                in_projects = False
                continue
            words = line.split()
            if (
                in_projects
                and len(words) >= 2
                and len(line) <= 110
                and re.fullmatch(r"[a-z]{2,4}", words[0])
                and words[1][:1].isupper()
                and not _BULLET_PREFIX_PATTERN.match(line)
                and not re.search(r"[.!?;:]$", line)
            ):
                suspicious.append(line)

    ocr_lines = [
        _strip_bullet_prefix(line.strip())
        for line in ocr_text.splitlines()
        if line.strip() and not _BULLET_PREFIX_PATTERN.match(line.strip())
    ]
    replacements = {}
    for fragment in suspicious:
        fragment_tokens = _normalized_for_grounding(fragment).split()
        suffix = fragment_tokens[1:]
        if not suffix:
            continue

        candidates = []
        for candidate in ocr_lines:
            candidate_tokens = _normalized_for_grounding(candidate).split()
            if (
                len(candidate_tokens) > len(suffix)
                and candidate_tokens[1:1 + len(suffix)] == suffix
                and candidate[:1].isupper()
                and len(candidate) <= 110
                and not re.search(r"[.!?;:]$", candidate)
            ):
                candidates.append(candidate.strip())

        unique_candidates = list(dict.fromkeys(candidates))
        if len(unique_candidates) == 1:
            replacements[fragment] = unique_candidates[0]

    if not replacements:
        return text

    restored_lines = []
    for line in text.splitlines():
        stripped = line.strip()
        restored_lines.append(replacements.get(stripped, line))
    return "\n".join(restored_lines)


def extract_text_from_pdf(pdf_path: str) -> str:
    """Extract selectable text from a PDF. Scanned/image-only PDFs need OCR."""
    try:
        chunks: list[str] = []
        with fitz.open(pdf_path) as document:
            if document.is_encrypted:
                raise ValueError("The PDF is password-protected and cannot be read.")
            pages = list(document)
            page_texts = [
                _join_hyphenated_project_title_wraps(page.get_text("text", sort=True))
                for page in pages
            ]
            combined_text = "\n".join(page_texts)
            suspicious_titles = _suspected_truncated_project_titles(combined_text)

            # OCR only pages that contain a likely truncated project heading.
            # This keeps normal CV processing fast and uses OCR strictly as a
            # source-recovery fallback, never as a title-generation mechanism.
            for page_index, page_text in enumerate(page_texts):
                page_suspects = [
                    fragment for fragment in suspicious_titles
                    if any(line.strip() == fragment for line in page_text.splitlines())
                ]
                if not page_suspects:
                    continue
                try:
                    ocr_page = pages[page_index].get_textpage_ocr(
                        language="eng",
                        dpi=250,
                        full=True,
                    )
                    ocr_text = pages[page_index].get_text(
                        "text",
                        textpage=ocr_page,
                        sort=True,
                    )
                    restored = _restore_truncated_project_titles_from_ocr(
                        page_text,
                        ocr_text,
                        suspected_fragments=page_suspects,
                    )
                    if restored != page_text:
                        page_texts[page_index] = restored
                        logger.info(
                            "[PDF] Restored a truncated project heading from page %s OCR.",
                            page_index + 1,
                        )
                except Exception as ocr_exc:
                    logger.warning(
                        "[PDF] Optional OCR fallback was unavailable for page %s: %s",
                        page_index + 1,
                        ocr_exc,
                    )
            chunks.extend(page_texts)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"The PDF could not be read: {exc}") from exc

    text = _compact_text("\n".join(chunks))
    if not text:
        raise ValueError(
            "The PDF contains no selectable text. If this is a scanned or photographed resume, "
            "OCR (for example, Tesseract) must be added before processing."
        )
    return text