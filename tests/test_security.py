from src.config import INSECURE_JWT_DEFAULT, Settings
from src.shared.api.security import reset_rate_limits


async def login(client, email, password="demo123", organization="acme"):
    return await client.post("/api/auth/login", json={
        "email": email,
        "password": password,
        "organization": organization,
    })


def test_production_rejects_default_jwt_secret(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("JWT_SECRET", INSECURE_JWT_DEFAULT)
    try:
        Settings()
        assert False, "production should reject the default JWT secret"
    except Exception as exc:
        assert "JWT_SECRET" in str(exc)


def test_production_disables_demo_seed(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("JWT_SECRET", "a-unique-production-secret-value")
    monkeypatch.delenv("SEED_DEMO", raising=False)
    settings = Settings()
    assert settings.seed_demo is False


def test_production_can_opt_in_demo_seed(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("JWT_SECRET", "a-unique-production-secret-value")
    monkeypatch.setenv("SEED_DEMO", "true")
    settings = Settings()
    assert settings.seed_demo is True


async def test_unauthenticated_desk_routes_are_rejected(client):
    denied = [
        ("GET", "/api/auth/me"),
        ("GET", "/api/tickets"),
        ("GET", "/api/desks"),
        ("GET", "/api/manager/dashboard"),
        ("GET", "/api/admin/users"),
        ("POST", "/api/internal/assignment-sweep"),
    ]
    for method, path in denied:
        response = await client.request(method, path)
        assert response.status_code in {401, 403}, (path, response.status_code, response.text)


async def test_email_intake_requires_token(client):
    response = await client.post("/api/integrations/email", json={
        "from_email": "someone@acme.test",
        "subject": "VPN help",
        "body": "Please help me configure VPN.",
    })
    assert response.status_code == 401


async def test_email_intake_with_token_creates_ticket(client):
    response = await client.post(
        "/api/integrations/email",
        headers={"X-Ingest-Token": "dev-ingest-token"},
        json={
            "from_email": "employee@acme.test",
            "subject": "VPN will not connect",
            "body": "I cannot connect to the company VPN from my MacBook.",
            "organization": "acme",
            "desk_slug": "it",
        },
    )
    assert response.status_code == 200, response.text
    assert response.json()["number"]


async def test_login_rate_limit(client):
    from src.config import settings
    previous = settings.login_max_attempts
    settings.login_max_attempts = 3
    reset_rate_limits()
    try:
        last = None
        for _ in range(5):
            last = await login(client, "employee@acme.test", "wrong-password")
        assert last.status_code == 429
    finally:
        settings.login_max_attempts = previous
        reset_rate_limits()


async def test_cron_requires_secret(client):
    response = await client.post("/api/internal/assignment-sweep")
    assert response.status_code == 401
    ok = await client.post(
        "/api/internal/assignment-sweep",
        headers={"X-Cron-Secret": "dev-cron-secret"},
    )
    assert ok.status_code == 200, ok.text


async def test_security_headers_present(client):
    response = await client.get("/health")
    assert response.headers.get("x-content-type-options") == "nosniff"
    assert response.headers.get("x-frame-options") == "DENY"
    assert response.headers.get("referrer-policy") == "same-origin"


def test_production_rejects_short_jwt_secret(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("JWT_SECRET", "short-secret")
    try:
        Settings()
        assert False, "production should reject a short JWT secret"
    except Exception as exc:
        assert "JWT_SECRET" in str(exc)


async def test_login_sets_httponly_session_cookie(client):
    response = await login(client, "employee@acme.test")
    assert response.status_code == 200
    cookie_header = response.headers.get("set-cookie", "")
    assert "aigenius_session=" in cookie_header
    assert "httponly" in cookie_header.lower()
    me = await client.get("/api/auth/me")
    assert me.status_code == 200, me.text
    assert me.json()["user"]["email"] == "employee@acme.test"
    logged_out = await client.post("/api/auth/logout")
    assert logged_out.status_code == 200
    denied = await client.get("/api/auth/me")
    assert denied.status_code == 401


async def test_login_sets_httponly_session_cookie(client):
    response = await login(client, "employee@acme.test")
    assert response.status_code == 200
    cookie_header = response.headers.get("set-cookie", "")
    assert "aigenius_session=" in cookie_header
    assert "httponly" in cookie_header.lower()
    me = await client.get("/api/auth/me")
    assert me.status_code == 200, me.text
    assert me.json()["user"]["email"] == "employee@acme.test"
    logged_out = await client.post("/api/auth/logout")
    assert logged_out.status_code == 200
    denied = await client.get("/api/auth/me")
    assert denied.status_code == 401


async def test_cron_accepts_vercel_bearer(client):
    response = await client.get(
        "/api/internal/sla-sweep",
        headers={"Authorization": "Bearer dev-cron-secret"},
    )
    assert response.status_code == 200, response.text


async def test_duplicate_user_is_rejected(client):
    admin = await login(client, "admin@acme.test")
    headers = {"Authorization": f"Bearer {admin.json()['token']}"}
    created = await client.post("/api/admin/users", headers=headers, json={
        "email": "new.person@acme.test",
        "name": "New Person",
        "role": "requester",
        "password": "longenough",
    })
    assert created.status_code == 200, created.text
    again = await client.post("/api/admin/users", headers=headers, json={
        "email": "new.person@acme.test",
        "name": "New Person",
        "role": "requester",
        "password": "longenough",
    })
    assert again.status_code == 400


async def test_executable_upload_is_rejected(client):
    employee = await login(client, "employee@acme.test")
    token = employee.json()["token"]
    headers = {"Authorization": f"Bearer {token}"}
    desks = (await client.get("/api/desks", headers=headers)).json()
    it = next(desk for desk in desks if desk["slug"] == "it")
    laptop = next(item for item in it["request_types"] if item["name"] == "Laptop issues")
    created = await client.post("/api/tickets", headers=headers, json={
        "desk_id": it["id"],
        "request_type_id": laptop["id"],
        "subject": "Laptop will not boot",
        "content": "My laptop stays on a black screen after the update.",
        "custom_fields": {"device_id": "MBP-19", "os": "macOS"},
    })
    assert created.status_code == 200, created.text
    blocked = await client.post(
        f"/api/tickets/{created.json()['id']}/attachments",
        headers=headers,
        files={"file": ("payload.exe", b"MZ", "application/octet-stream")},
    )
    assert blocked.status_code == 400


async def test_sla_and_triage_legacy_routes(client):
    ingested = await client.post("/sla/tickets", json={
        "tickets": [{
            "id": "SLA-TEST-1",
            "priority": "high",
            "customer_tier": "enterprise",
            "status": "open",
            "subject": "CASB Salesforce sync not working",
            "content": "Our CASB integration with Salesforce has stopped syncing data.",
            "created_at": "2026-12-26T10:00:00Z",
            "updated_at": "2026-12-26T10:00:00Z",
        }]
    })
    assert ingested.status_code == 200, ingested.text
    dashboard = await client.get("/sla/dashboard")
    assert dashboard.status_code == 200
    classified = await client.post("/triage/classify", json={
        "ticket_id": "TICKET-001",
        "subject": "CASB Salesforce sync issue",
        "content": "Our CASB integration with Salesforce has stopped syncing data since yesterday.",
    })
    assert classified.status_code in {200, 503}, classified.text
    stats = await client.get("/triage/stats")
    assert stats.status_code in {200, 503}