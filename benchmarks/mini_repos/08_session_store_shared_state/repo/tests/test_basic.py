from store import SessionStore


def test_default_viewer_role_and_grant():
    store = SessionStore()
    s1 = store.create_session("s1", "alice")
    assert s1.roles == ["viewer"]
    store.grant_role("s1", "editor")
    assert "editor" in store.get_session("s1").roles
