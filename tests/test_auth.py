"""Dashboard sign-in for the static-site frontend: the admin, the users it manages, access + refresh tokens
(app/sessions.py, app/routes/auth.py, app/routes/users.py)."""

from __future__ import annotations

import pytest

from app import sessions
from app.routes import auth as auth_routes

ADMIN = ("boss", "admin-pass-123")
KEY = {"X-API-Key": "test-key"}


@pytest.fixture(autouse=True)
def _signin(monkeypatch):
    monkeypatch.setenv("ADMIN_USERNAME", ADMIN[0])
    monkeypatch.setenv("ADMIN_PASSWORD", ADMIN[1])
    monkeypatch.setattr(auth_routes, "FAIL_DELAY_SECONDS", 0)
    monkeypatch.setattr(sessions, "PBKDF2_ITERATIONS", 1000)  # fast tests; the real count is checked below
    sessions.guard.reset()
    sessions.forget()
    yield
    sessions.guard.reset()
    sessions.forget()


def login(client, username, password, ip=None):
    headers = {"X-Forwarded-For": ip} if ip else {}
    return client.post("/auth/login", json={"username": username, "password": password}, headers=headers)


def bearer(r_or_token):
    token = r_or_token if isinstance(r_or_token, str) else r_or_token.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def admin_headers(client):
    r = login(client, *ADMIN)
    assert r.status_code == 200, r.text
    return bearer(r)


def make_user(client, username="ravi", password="ravi-pass-1", **extra):
    r = client.post("/v1/admin/users", json={"username": username, "name": extra.pop("name", "Ravi"), "password": password, **extra}, headers=admin_headers(client))
    assert r.status_code == 201, r.text
    return r.json()


def test_admin_signs_in_and_gets_both_tokens(client):
    r = login(client, "BOSS", ADMIN[1])  # the username ignores case
    assert r.status_code == 200
    j = r.json()
    assert j["user"] == {"username": "boss", "name": "Admin", "role": "admin", "via": "sign-in"}
    assert j["token_type"] == "bearer" and j["access_token"].startswith("a2.") and j["refresh_token"].startswith("r2.")
    assert j["refresh_expires_at"] - j["access_expires_at"] == 30 * 86400 - 4 * 3600  # 4 h access, 30 days refresh
    assert client.get("/auth/me", headers=bearer(r)).json()["role"] == "admin"
    assert client.get("/v1/agents", headers=bearer(r)).status_code == 200
    assert client.get("/v1/admin/users", headers=bearer(r)).json() == {"users": []}
    # the key (the frontend's own server) counts as the admin
    assert client.get("/auth/me", headers=KEY).json()["role"] == "admin"
    assert client.get("/v1/admin/users", headers=KEY).status_code == 200


def test_admin_makes_a_user_who_signs_in_but_cannot_manage_users(client):
    u = make_user(client)
    assert u["username"] == "ravi" and u["active"] and u["last_login_at"] is None and "password_hash" not in u
    r = login(client, "ravi", "ravi-pass-1")
    assert r.status_code == 200
    assert r.json()["user"] == {"username": "ravi", "name": "Ravi", "role": "user", "via": "sign-in"}
    h = bearer(r)
    assert client.get("/v1/agents", headers=h).status_code == 200
    assert client.get("/auth/me", headers=h).json()["role"] == "user"
    r2 = client.get("/v1/admin/users", headers=h)
    assert r2.status_code == 403 and "admin" in r2.json()["detail"]
    assert client.post("/v1/admin/users", json={"username": "x" * 5, "password": "12345678"}, headers=h).status_code == 403
    listed = client.get("/v1/admin/users", headers=KEY).json()["users"]
    assert listed[0]["last_login_at"] is not None


def test_only_an_active_user_signs_in_and_switching_off_signs_them_out(client):
    u = make_user(client, active=False)
    r = login(client, "ravi", "ravi-pass-1")
    assert r.status_code == 403 and "switched off" in r.json()["detail"]
    # a wrong password on a switched-off account says nothing about the account
    assert login(client, "ravi", "nope-nope").status_code == 401
    adm = admin_headers(client)
    assert client.put(f"/v1/admin/users/{u['id']}", json={"active": True}, headers=adm).json()["active"]
    r = login(client, "ravi", "ravi-pass-1")
    assert r.status_code == 200
    access, refresh = r.json()["access_token"], r.json()["refresh_token"]
    assert client.get("/v1/agents", headers=bearer(access)).status_code == 200
    client.put(f"/v1/admin/users/{u['id']}", json={"active": False}, headers=adm)
    assert client.get("/v1/agents", headers=bearer(access)).status_code == 401  # at once, not after the cache
    assert client.post("/auth/refresh", json={"refresh_token": refresh}).status_code == 401
    # switched on again, the old tokens stay dead: a new sign-in is needed
    client.put(f"/v1/admin/users/{u['id']}", json={"active": True}, headers=adm)
    assert client.get("/v1/agents", headers=bearer(access)).status_code == 401
    assert login(client, "ravi", "ravi-pass-1").status_code == 200


def test_edit_name_username_and_password(client):
    u = make_user(client)
    adm = admin_headers(client)
    old = login(client, "ravi", "ravi-pass-1").json()
    # a new name or username keeps the user signed in
    r = client.put(f"/v1/admin/users/{u['id']}", json={"name": "Ravi Kumar", "username": "ravi.k"}, headers=adm)
    assert r.status_code == 200 and r.json()["username"] == "ravi.k" and r.json()["name"] == "Ravi Kumar"
    assert client.get("/auth/me", headers=bearer(old["access_token"])).json() == {"username": "ravi.k", "name": "Ravi Kumar", "role": "user", "via": "sign-in"}
    assert login(client, "ravi", "ravi-pass-1").status_code == 401
    # a new password signs them out everywhere
    client.put(f"/v1/admin/users/{u['id']}", json={"password": "brand-new-pass"}, headers=adm)
    assert client.get("/auth/me", headers=bearer(old["access_token"])).status_code == 401
    assert client.post("/auth/refresh", json={"refresh_token": old["refresh_token"]}).status_code == 401
    assert login(client, "ravi.k", "ravi-pass-1").status_code == 401
    assert login(client, "ravi.k", "brand-new-pass").status_code == 200
    # bad edits
    assert client.put(f"/v1/admin/users/{u['id']}", json={"password": "short"}, headers=adm).status_code == 422
    assert client.put(f"/v1/admin/users/{u['id']}", json={"username": None}, headers=adm).status_code == 422
    assert client.put("/v1/admin/users/nope", json={"name": "x"}, headers=adm).status_code == 404


def test_usernames_are_unique_and_never_the_admins(client):
    make_user(client)
    adm = admin_headers(client)
    r = client.post("/v1/admin/users", json={"username": "RAVI", "password": "another-pass"}, headers=adm)
    assert r.status_code == 409 and "taken" in r.json()["detail"]
    r = client.post("/v1/admin/users", json={"username": "boss", "password": "another-pass"}, headers=adm)
    assert r.status_code == 409 and "admin" in r.json()["detail"]
    other = client.post("/v1/admin/users", json={"username": "meena", "password": "meena-pass"}, headers=adm).json()
    assert client.put(f"/v1/admin/users/{other['id']}", json={"username": "ravi"}, headers=adm).status_code == 409
    assert client.post("/v1/admin/users", json={"username": "a b", "password": "another-pass"}, headers=adm).status_code == 422
    assert client.post("/v1/admin/users", json={"username": "ok_name", "password": "short"}, headers=adm).status_code == 422


def test_delete_signs_the_user_out(client):
    u = make_user(client)
    r = login(client, "ravi", "ravi-pass-1").json()
    adm = admin_headers(client)
    assert client.delete(f"/v1/admin/users/{u['id']}", headers=adm).status_code == 204
    assert client.get("/v1/agents", headers=bearer(r["access_token"])).status_code == 401
    assert client.post("/auth/refresh", json={"refresh_token": r["refresh_token"]}).status_code == 401
    assert login(client, "ravi", "ravi-pass-1").status_code == 401
    assert client.delete(f"/v1/admin/users/{u['id']}", headers=adm).status_code == 404
    assert client.get("/v1/admin/users", headers=adm).json() == {"users": []}


def test_refresh_gives_a_new_pair_and_tokens_keep_their_kind(client):
    make_user(client)
    j = login(client, "ravi", "ravi-pass-1").json()
    r = client.post("/auth/refresh", json={"refresh_token": j["refresh_token"]})
    assert r.status_code == 200
    n = r.json()
    assert n["user"]["username"] == "ravi" and n["access_token"].startswith("a2.") and n["refresh_token"].startswith("r2.")
    assert client.get("/v1/agents", headers=bearer(n["access_token"])).status_code == 200
    # an access token is no refresh token, and the other way round
    assert client.post("/auth/refresh", json={"refresh_token": j["access_token"]}).status_code == 401
    assert client.get("/v1/agents", headers=bearer(j["refresh_token"])).status_code == 401
    # the admin refreshes too
    a = login(client, *ADMIN).json()
    assert client.post("/auth/refresh", json={"refresh_token": a["refresh_token"]}).json()["user"]["role"] == "admin"


def test_access_token_expires_after_its_hours(monkeypatch):
    monkeypatch.setenv("BACKEND_API_KEY", "k")
    monkeypatch.setenv("ACCESS_TOKEN_HOURS", "4")
    token, expires = sessions.issue(sessions.ACCESS, "u1", "1", now=1_000_000)
    assert expires == 1_000_000 + 4 * 3600
    assert sessions.read_token(token, sessions.ACCESS, now=expires - 1) == ("u1", "1")
    assert sessions.read_token(token, sessions.ACCESS, now=expires) is None
    assert sessions.read_token(token, sessions.REFRESH, now=expires - 1) is None


def test_wrong_passwords_bad_tokens_and_the_guard(client):
    make_user(client)
    assert login(client, "ravi", "guess").json()["detail"].startswith("Wrong username or password")
    assert login(client, "nobody", "guess").json()["detail"].startswith("Wrong username or password")
    assert login(client, "boss", "guess").status_code == 401
    token = login(client, "ravi", "ravi-pass-1").json()["access_token"]
    for bad in (token[:-1] + "x", "a2.u.1.99999999999.abc", "nonsense"):
        assert client.get("/v1/agents", headers=bearer(bad)).status_code == 401
    assert client.get("/v1/agents", headers={"Authorization": f"Basic {token}"}).status_code == 401
    assert client.get("/auth/me", params={"token": token}).status_code == 200  # the live stream's way
    sessions.guard.reset()
    for _ in range(sessions.MAX_FAILURES_PER_CLIENT):
        assert login(client, "ravi", "guess", ip="1.2.3.4").status_code == 401
    r = login(client, "ravi", "ravi-pass-1", ip="1.2.3.4")
    assert r.status_code == 429 and "15 minutes" in r.json()["detail"]
    assert login(client, "ravi", "ravi-pass-1", ip="5.6.7.8").status_code == 200


def test_changing_the_admin_password_or_the_key_signs_out(client, monkeypatch):
    a = login(client, *ADMIN).json()
    make_user(client)
    u = login(client, "ravi", "ravi-pass-1").json()
    monkeypatch.setenv("ADMIN_PASSWORD", "a-new-admin-pass")
    assert client.get("/auth/me", headers=bearer(a["access_token"])).status_code == 401
    assert client.post("/auth/refresh", json={"refresh_token": a["refresh_token"]}).status_code == 401
    assert client.get("/auth/me", headers=bearer(u["access_token"])).status_code == 200  # users are not touched
    monkeypatch.setenv("BACKEND_API_KEY", "another-key")
    assert client.get("/auth/me", headers=bearer(u["access_token"])).status_code == 401


def test_no_admin_password_means_no_admin_sign_in(client, monkeypatch):
    monkeypatch.setenv("ADMIN_PASSWORD", "")
    r = login(client, "boss", "anything")
    assert r.status_code == 503 and "ADMIN_PASSWORD" in r.json()["detail"]
    assert client.post("/auth/login", json={"username": "boss", "password": ""}).status_code == 422


def test_passwords_are_hashed_slowly_and_checked(monkeypatch):
    monkeypatch.setattr(sessions, "PBKDF2_ITERATIONS", 200_000)
    h = sessions.hash_password("secret-one")
    assert h.startswith("pbkdf2_sha256$200000$") and "secret-one" not in h
    assert sessions.check_password("secret-one", h) and not sessions.check_password("secret-two", h)
    assert not sessions.check_password("x", "garbage")


def test_guard_window_and_global_cap():
    g = sessions.LoginGuard()
    for i in range(sessions.MAX_FAILURES_PER_CLIENT):
        g.failed("a", now=100.0 + i)
    assert g.blocked("a", now=200.0)
    assert not g.blocked("a", now=100.0 + sessions.WINDOW_SECONDS + sessions.MAX_FAILURES_PER_CLIENT)
    g.reset()
    for i in range(sessions.MAX_FAILURES_ALL):
        g.failed(f"ip{i}", now=100.0)
    assert g.blocked("someone-new", now=101.0)


def test_cors_lets_the_static_site_read_download_names(monkeypatch, llm, ml):
    from fastapi.testclient import TestClient

    from app import config
    from app.main import create_app

    from . import fakes

    monkeypatch.setattr(config, "CORS_ORIGINS", ["https://frontend.example"])
    app = create_app(services=fakes.services(llm=llm, ml=ml), run_scheduler=False)
    with TestClient(app) as c:
        r = c.options(
            "/auth/refresh",
            headers={"Origin": "https://frontend.example", "Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "content-type"},
        )
        assert r.headers.get("access-control-allow-origin") == "https://frontend.example"
        r = c.get("/health", headers={"Origin": "https://frontend.example"})
        assert "content-disposition" in r.headers.get("access-control-expose-headers", "").lower()
