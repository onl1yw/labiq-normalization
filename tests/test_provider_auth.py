import pytest

from labnorm.provider_auth import require_provider_api_key


def test_explicit_provider_key_is_required() -> None:
    assert require_provider_api_key("  job-key  ") == "job-key"

    with pytest.raises(RuntimeError, match="must be provided explicitly"):
        require_provider_api_key(None)


def test_environment_key_is_not_used(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "server-secret-must-be-ignored")

    with pytest.raises(RuntimeError, match="must be provided explicitly"):
        require_provider_api_key(None)
