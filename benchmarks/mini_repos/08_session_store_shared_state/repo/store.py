"""In-memory session store."""

from models import DEFAULT_ROLES, Session


class SessionStore:
    def __init__(self) -> None:
        self._sessions: dict[str, Session] = {}

    def create_session(self, session_id: str, user_id: str, roles: list[str] | None = None) -> Session:
        # BUG: roles defaults to empty list instead of viewer role.
        session = Session(user_id=user_id, roles=roles if roles is not None else [])
        self._sessions[session_id] = session
        return session

    def grant_role(self, session_id: str, role: str) -> None:
        session = self._sessions[session_id]
        if role not in session.roles:
            session.roles.append(role)

    def get_session(self, session_id: str) -> Session:
        return self._sessions[session_id]
