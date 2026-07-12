import pytest

from labnorm.env import api_key_configured, resolve_api_key


def test_explicit_api_key_takes_precedence(monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GEMINI_API_KEY", "environment-key")

    assert resolve_api_key("job-key", "GEMINI_API_KEY") == "job-key"


def test_missing_api_key_is_rejected(monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    with pytest.raises(RuntimeError, match="GEMINI_API_KEY is missing"):
        resolve_api_key(None, "GEMINI_API_KEY")


def test_api_key_configuration_is_reported_without_exposing_value(monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GEMINI_API_KEY", "server-secret")

    assert api_key_configured("GEMINI_API_KEY") is True
