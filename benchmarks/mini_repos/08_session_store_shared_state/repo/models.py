"""Session model definitions."""

from dataclasses import dataclass

DEFAULT_ROLES: list[str] = ["viewer"]


@dataclass
class Session:
    user_id: str
    roles: list[str]
