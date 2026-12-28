"""Text-based proxy-indicator screening and its documented limitations."""
from __future__ import annotations

from .core import *  # noqa: F401,F403

def evaluate_bias(cv_text: str) -> dict:
    """Flag a few textual proxy indicators; this is not a complete bias audit."""
    text_lower = cv_text.casefold()
    warnings: list[str] = []
    detected_fields: list[str] = []

    if re.search(r"\b(photo|photograph|picture|fotografie|poză|poza)\b", text_lower):
        detected_fields.append("photo_mention")
        warnings.append(
            "The resume text mentions a photo. This text-based test does not reliably detect images embedded in the PDF."
        )

    if re.search(r"\b(married|single|divorced|children|family|căsătorit|casatorit|necăsătorit|necasatorit|copii)\b", text_lower):
        detected_fields.append("family_or_marital_status_mention")
        warnings.append("The resume text appears to mention marital status or family information.")

    if re.search(r"\b(date of birth|born on|data nașterii|data nasterii)\b", text_lower):
        detected_fields.append("date_of_birth_mention")
        warnings.append("The resume text appears to mention a date of birth.")

    count = len(detected_fields)
    level = "Low" if count == 0 else ("Medium" if count == 1 else "High")
    recommendation = (
        "None of the configured textual indicators were detected. Their absence does not prove that the algorithm is fair."
        if count == 0 else
        "Review whether this information is necessary for recruitment and separately test its impact on the score."
    )
    return {
        "bias_level": level,
        "risk_score_factors": count,
        "detected_fields": detected_fields,
        "warnings": warnings,
        "recommendation": recommendation,
        "scope_note": (
            "This is only a heuristic screening of textual mentions. It does not detect all sensitive data, "
            "does not inspect the actual photograph, and is not by itself a measure of algorithmic fairness."
        ),
    }
