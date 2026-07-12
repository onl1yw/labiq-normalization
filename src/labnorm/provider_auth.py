from __future__ import annotations


def require_provider_api_key(value: str | None) -> str:
    """Require an explicitly supplied per-request provider key."""
    resolved = (value or "").strip()
    if not resolved:
        raise RuntimeError("Gemini API key must be provided explicitly")
    return resolved
