from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_frontend_keeps_caller_key_in_session_storage_only() -> None:
    frontend = "\n".join(
        path.read_text(encoding="utf-8")
        for path in sorted((ROOT / "web").iterdir())
        if path.is_file()
    )

    assert "X-Gemini-Api-Key" in frontend
    assert "sessionStorage" in frontend
    assert "labnorm_gemini_key" in frontend
    assert "localStorage" not in frontend
    assert "GEMINI_API_KEY" not in frontend


def test_frontend_guards_submission_storage_and_csv_boundaries() -> None:
    script = (ROOT / "web/app.js").read_text(encoding="utf-8")
    styles = (ROOT / "web/styles.css").read_text(encoding="utf-8")

    assert '"Idempotency-Key": submissionId' in script
    assert "if (state.starting) return" in script
    assert 'status: submissionUnknown ? "submission_unknown" : "selected"' in script
    assert "discardUnknownSession" in script
    assert script.count('sessionStorage.removeItem("labnorm_gemini_key")') >= 2
    assert "MAX_IMAGE_LONG_SIDE = 3072" in script
    assert "optimizeImage(file)" in script
    assert "waitForServer(token)" in script
    assert 'fetchWithTimeout("/api/ready"' in script
    assert "TRANSIENT_SERVER_STATUSES" in script
    assert "navigator.locks.request(SESSION_LOCK" in script
    assert "if (!await releasePendingJob()) schedulePendingRelease()" in script
    assert "pointer-events: none" in styles
    assert 'headers: {"Cache-Control": "no-store"}' not in script
    assert "/^\\s*[=+\\-@]/" in script


def test_web_deployment_has_no_server_side_provider_secret() -> None:
    compose = (ROOT / "compose.yaml").read_text(encoding="utf-8")

    assert "GEMINI_API_KEY" not in compose
    assert "OPENROUTER_API_KEY" not in compose
    assert "env_file:" not in compose


def test_frontend_response_blocks_embedding_and_untrusted_scripts() -> None:
    nginx = (ROOT / "docker/nginx/default.conf.template").read_text(encoding="utf-8")

    assert "Content-Security-Policy" in nginx
    assert "frame-ancestors 'none'" in nginx
    assert "script-src 'self'" in nginx
    assert 'X-Content-Type-Options "nosniff"' in nginx


def test_online_pipeline_has_no_user_data_persistence() -> None:
    sources = "\n".join(
        (ROOT / "src/labnorm" / name).read_text(encoding="utf-8")
        for name in (
            "api.py",
            "app_pipeline.py",
            "normalization_service.py",
            "ocr_row_pipeline.py",
            "web_jobs.py",
        )
    )

    for marker in ("write_bytes(", "write_text(", "write_json(", "_write_csv(", "ocr_cache"):
        assert marker not in sources


def test_build_contexts_exclude_local_secrets_and_materials() -> None:
    dockerignore = (ROOT / ".dockerignore").read_text(encoding="utf-8")
    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8")

    assert dockerignore.startswith("*\n")
    assert ".env" in dockerignore
    assert "outputs/" in dockerignore
    assert ".env" in gitignore
    assert "outputs/" in gitignore


def test_local_backend_bundles_versioned_fsli_without_embedding_cache() -> None:
    dockerfile = (ROOT / "Dockerfile.backend").read_text(encoding="utf-8")

    assert "fsli_3.64_csv.zip" in dockerfile
    assert "1.2.643.5.1.13.13.11.1080_3.64.csv" in dockerfile
    assert "fsli_documents_cache.tar.gz" not in dockerfile
    assert "LABNORM_REQUIRE_REFERENCE_CACHE=1" not in dockerfile
