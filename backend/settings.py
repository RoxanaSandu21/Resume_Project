"""Shared backend paths and upload limits."""
import os
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", str(BACKEND_DIR / "uploaded_cvs"))).expanduser().resolve()
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(10 * 1024 * 1024)))

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
