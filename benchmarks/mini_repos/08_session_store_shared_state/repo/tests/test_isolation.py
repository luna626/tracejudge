from store import SessionStore


def test_sessions_do_not_share_mutable_role_list():
    store = SessionStore()
    store.create_session("s1", "alice")
    store.grant_role("s1", "admin")

    s2 = store.create_session("s2", "bob")
    assert s2.roles == ["viewer"]
    assert "admin" not in s2.roles
