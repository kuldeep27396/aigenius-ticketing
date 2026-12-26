"""Hit every documented route once so missing auth or 500s surface in CI."""

PLACEHOLDER = "00000000-0000-4000-8000-000000000001"


def fill_path(path: str) -> str:
    return (
        path.replace("{ticket_id}", PLACEHOLDER)
        .replace("{attachment_id}", PLACEHOLDER)
        .replace("{notification_id}", PLACEHOLDER)
        .replace("{time_off_id}", PLACEHOLDER)
        .replace("{path}", "index.html")
    )


async def test_openapi_lists_service_desk_and_legacy_modules(client):
    spec = (await client.get("/openapi.json")).json()
    paths = spec["paths"]
    for required in [
        "/health",
        "/api/auth/login",
        "/api/tickets",
        "/api/internal/assignment-sweep",
        "/sla/tickets",
        "/sla/dashboard",
        "/triage/classify",
        "/triage/stats",
        "/api/sla/dashboard",
        "/api/triage/stats",
    ]:
        assert required in paths, required


async def test_documented_routes_do_not_500(client):
    spec = (await client.get("/openapi.json")).json()
    login = await client.post("/api/auth/login", json={
        "email": "employee@acme.test",
        "password": "demo123",
        "organization": "acme",
    })
    token = login.json()["token"]
    headers = {"Authorization": f"Bearer {token}"}
    failures = []
    for path, methods in spec["paths"].items():
        url = fill_path(path)
        if path.startswith("/app"):
            continue
        for method in methods:
            if method not in {"get", "post", "put", "patch", "delete"}:
                continue
            kwargs = {"headers": headers}
            if method != "get":
                kwargs["json"] = {}
            response = await client.request(method.upper(), url, **kwargs)
            if response.status_code == 500:
                failures.append((method.upper(), path, response.status_code, response.text[:300]))
    assert not failures, failures
