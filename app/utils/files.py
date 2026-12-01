"""File validation, sanitization, and hashing utilities."""
from __future__ import annotations

import hashlib
import re
import unicodedata
from pathlib import Path
from typing import Tuple

from app.utils.logging import get_logger

log = get_logger(__name__)

# Characters allowed in stored filenames
_SAFE_FILENAME_RE = re.compile(r"[^\w\s\-._()]")


def sanitize_filename(filename: str) -> str:
    """
    Return a safe filename stripped of path components and dangerous characters.

    Prevents:
    - Path traversal (../../etc/passwd)
    - Null bytes
    - Leading dots that create hidden files
    - Excessively long names
    """
    # Normalise unicode
    filename = unicodedata.normalize("NFKD", filename)
    # Strip any directory components
    filename = Path(filename).name
    # Remove null bytes
    filename = filename.replace("\x00", "")
    # Replace unsafe characters with underscore
    filename = _SAFE_FILENAME_RE.sub("_", filename)
    # Strip leading dots and spaces
    filename = filename.lstrip(". ")
    # Truncate if absurdly long (keep extension)
    if len(filename) > 200:
        stem = Path(filename).stem[:190]
        suffix = Path(filename).suffix
        filename = stem + suffix
    # Fallback
    if not filename:
        filename = "upload"
    return filename


def is_safe_path(base: Path, target: Path) -> bool:
    """Return True only if *target* is inside *base* (no path traversal)."""
    try:
        target.resolve().relative_to(base.resolve())
        return True
    except ValueError:
        return False


def compute_sha256(data: bytes) -> str:
    """Return hex SHA-256 digest of *data*."""
    return hashlib.sha256(data).hexdigest()


def validate_file(
    filename: str,
    content: bytes,
    allowed_extensions: list[str],
    max_bytes: int,
) -> Tuple[bool, str]:
    """
    Validate uploaded file content and name.

    Returns (is_valid, error_message). error_message is empty string when valid.
    """
    if not content:
        return False, "The uploaded file is empty."

    if len(content) > max_bytes:
        mb = max_bytes / (1024 * 1024)
        return False, f"File exceeds the {mb:.0f} MB size limit."

    ext = Path(filename).suffix.lower()
    if ext not in allowed_extensions:
        return False, (
            f"Unsupported file type '{ext}'. "
            f"Allowed: {', '.join(allowed_extensions)}"
        )

    # Basic magic-byte checks for PDF
    if ext == ".pdf" and not content.startswith(b"%PDF"):
        return False, "File does not appear to be a valid PDF (wrong header)."

    return True, ""
