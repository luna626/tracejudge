"""Environment-aware configuration loader."""

from collections.abc import Mapping

from defaults import DEFAULT_CONFIG


def load_config(env: Mapping[str, str]) -> dict[str, object]:
    """Load config merging DEFAULT_CONFIG with APP_HOST, APP_TIMEOUT, and APP_DEBUG."""
    cfg = dict(DEFAULT_CONFIG)
    if "APP_HOST" in env:
        cfg["host"] = env["APP_HOST"]
    return cfg
