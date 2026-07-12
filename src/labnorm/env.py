from __future__ import annotations

import os
from pathlib import Path


def load_dotenv(path: str | Path = ".env") -> None:
    env_path = Path(path)
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def resolve_api_key(value: str | None, env_name: str) -> str:
    load_dotenv()
    resolved = (value or os.getenv(env_name) or "").strip()
    if not resolved:
        raise RuntimeError(f"{env_name} is missing. Put it in .env or provide it explicitly.")
    return resolved


def api_key_configured(env_name: str) -> bool:
    load_dotenv()
    return bool((os.getenv(env_name) or "").strip())
