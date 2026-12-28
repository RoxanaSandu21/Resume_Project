"""Small HTTP client for the local FastAPI backend."""
import os
from typing import Any

import requests

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")
CONNECT_TIMEOUT = (4, 8)
NORMAL_TIMEOUT = (5, 30)
PROCESSING_TIMEOUT = (10, 1800)


def api_request(
    method: str,
    path: str,
    *,
    timeout: tuple[int, int] | int = NORMAL_TIMEOUT,
    **kwargs: Any,
) -> requests.Response:
    """Send an API request and let the page decide how to display failures."""
    return requests.request(
        method,
        f"{API_URL}{path}",
        timeout=timeout,
        **kwargs,
    )


def response_detail(response: requests.Response) -> str:
    """Return a readable detail from either a JSON or text API response."""
    try:
        payload = response.json()
    except ValueError:
        return response.text.strip() or f"HTTP {response.status_code}"

    if isinstance(payload, dict):
        detail = payload.get("detail") or payload.get("message")
        if isinstance(detail, str):
            return detail
        if detail is not None:
            return str(detail)

    return response.text.strip() or f"HTTP {response.status_code}"
