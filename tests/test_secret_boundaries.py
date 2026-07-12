from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_frontend_has_no_api_key_handling() -> None:
    frontend = "\n".join(
        path.read_text(encoding="utf-8")
        for path in sorted((ROOT / "web").iterdir())
        if path.is_file()
    )

    for marker in ("GEMINI_API_KEY", "X-Gemini-Api-Key", "labnorm_api_key"):
        assert marker not in frontend


def test_compose_passes_only_required_backend_secret() -> None:
    compose = (ROOT / "compose.yaml").read_text(encoding="utf-8")

    assert "GEMINI_API_KEY: ${GEMINI_API_KEY:-}" in compose
    assert "OPENROUTER_API_KEY" not in compose
    assert "env_file:" not in compose


def test_build_contexts_exclude_local_secrets_and_materials() -> None:
    dockerignore = (ROOT / ".dockerignore").read_text(encoding="utf-8")
    gcloudignore = (ROOT / ".gcloudignore").read_text(encoding="utf-8")

    assert dockerignore.startswith("*\n")
    assert ".env" in gcloudignore
    assert "Materials/" in gcloudignore
    assert "outputs/" in gcloudignore
