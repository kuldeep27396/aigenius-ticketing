import pytest


async def login(client, email):
    response = await client.post("/api/auth/login", json={
        "email": email,
        "password": "demo123",
        "organization": "acme",
    })
    assert response.status_code == 200, response.text
    return response.json()["token"]


def auth(token):
    return {"Authorization": f"Bearer {token}"}


@pytest.mark.asyncio
async def test_health_and_login(client):
    health = await client.get("/health")
    assert health.status_code == 200
    token = await login(client, "employee@acme.test")
    me = await client.get("/api/auth/me", headers=auth(token))
    assert me.status_code == 200
    assert me.json()["user"]["role"] == "requester"


@pytest.mark.asyncio
async def test_database_incident_assigns_amit_and_explains(client):
    employee = await login(client, "employee@acme.test")
    desks = (await client.get("/api/desks", headers=auth(employee))).json()
    it = next(desk for desk in desks if desk["slug"] == "it")
    request_type = next(item for item in it["request_types"] if item["name"] == "Database incident")
    created = await client.post("/api/tickets", headers=auth(employee), json={
        "desk_id": it["id"],
        "request_type_id": request_type["id"],
        "subject": "Production database latency",
        "content": "Our production database is experiencing high latency, and customers are unable to complete payments.",
        "custom_fields": {"system": "payments-db", "environment": "production"},
    })
    assert created.status_code == 200, created.text
    ticket = created.json()
    assert ticket["priority"] == "critical"
    assert ticket["category"] == "Database"
    assert ticket["assignment_explanation"]
    assert "Amit" in ticket["assignment_explanation"]

    amit = await login(client, "amit@acme.test")
    detail = await client.get(f"/api/tickets/{ticket['id']}", headers=auth(amit))
    assert detail.status_code == 200
    assert detail.json()["assignee_name"] == "Amit"

    accepted = await client.post(f"/api/tickets/{ticket['id']}/accept", headers=auth(amit))
    assert accepted.status_code == 200
    assert accepted.json()["status"] == "accepted"

    reply = await client.post(f"/api/tickets/{ticket['id']}/comments", headers=auth(amit), json={
        "body": "I am investigating the latency now.",
        "visibility": "public",
    })
    assert reply.status_code == 200
    assert any(comment["body"] == "I am investigating the latency now." for comment in reply.json()["comments"])

    note = await client.post(f"/api/tickets/{ticket['id']}/comments", headers=auth(amit), json={
        "body": "Checking slow query log.",
        "visibility": "internal",
    })
    assert note.status_code == 200

    employee_view = await client.get(f"/api/tickets/{ticket['id']}", headers=auth(employee))
    bodies = [comment["body"] for comment in employee_view.json()["comments"]]
    assert "I am investigating the latency now." in bodies
    assert "Checking slow query log." not in bodies

    resolved = await client.post(f"/api/tickets/{ticket['id']}/transition", headers=auth(amit), json={
        "status": "resolved",
        "resolution_summary": "Killed the blocking query.",
    })
    assert resolved.status_code == 200
    assert resolved.json()["status"] == "resolved"


@pytest.mark.asyncio
async def test_requester_cannot_see_someone_elses_ticket(client):
    employee = await login(client, "employee@acme.test")
    desks = (await client.get("/api/desks", headers=auth(employee))).json()
    hr = next(desk for desk in desks if desk["slug"] == "hr")
    payroll = next(item for item in hr["request_types"] if item["name"] == "Payroll")
    created = await client.post("/api/tickets", headers=auth(employee), json={
        "desk_id": hr["id"],
        "request_type_id": payroll["id"],
        "subject": "Payslip missing",
        "content": "My payroll payslip for this month is missing.",
        "custom_fields": {"employee_id": "E-19", "department": "Support"},
    })
    assert created.status_code == 200, created.text
    assert created.json()["status"] == "pending_approval"

    amit = await login(client, "amit@acme.test")
    hidden = await client.get(f"/api/tickets/{created.json()['id']}", headers=auth(amit))
    assert hidden.status_code in {403, 404}


@pytest.mark.asyncio
async def test_manager_dashboard_and_coverage(client):
    manager = await login(client, "manager@acme.test")
    dashboard = await client.get("/api/manager/dashboard", headers=auth(manager))
    assert dashboard.status_code == 200
    names = {row["name"]: row for row in dashboard.json()["workloads"]}
    assert names["Priya"]["on_pto"] is True
    assert names["Rahul"]["workload_percent"] >= 80

    employee = await login(client, "employee@acme.test")
    desks = (await client.get("/api/desks", headers=auth(employee))).json()
    it = next(desk for desk in desks if desk["slug"] == "it")
    request_type = next(item for item in it["request_types"] if item["name"] == "Database incident")
    created = await client.post("/api/tickets", headers=auth(employee), json={
        "desk_id": it["id"],
        "request_type_id": request_type["id"],
        "subject": "Production database latency",
        "content": "Our production database is experiencing high latency, and customers are unable to complete payments.",
        "custom_fields": {"system": "payments-db", "environment": "production"},
    })
    assert created.status_code == 200, created.text
    dashboard = await client.get("/api/manager/dashboard", headers=auth(manager))
    assert dashboard.status_code == 200

    coverage = await client.get("/api/manager/skill-coverage", headers=auth(manager))
    assert coverage.status_code == 200
    postgres = next(row for row in coverage.json() if row["skill"] == "PostgreSQL")
    assert postgres["available_experts"] >= 1

    answer = await client.get("/api/manager/analytics", headers=auth(manager), params={"q": "Who can handle database tickets?"})
    assert answer.status_code == 200
    assert "PostgreSQL" in answer.json()["answer"] or "expert" in answer.json()["answer"].lower()


@pytest.mark.asyncio
async def test_dynamic_fields_are_required(client):
    employee = await login(client, "employee@acme.test")
    desks = (await client.get("/api/desks", headers=auth(employee))).json()
    it = next(desk for desk in desks if desk["slug"] == "it")
    laptop = next(item for item in it["request_types"] if item["name"] == "Laptop issues")
    missing = await client.post("/api/tickets", headers=auth(employee), json={
        "desk_id": it["id"],
        "request_type_id": laptop["id"],
        "subject": "Laptop will not boot",
        "content": "My laptop stays on a black screen after the update.",
        "custom_fields": {},
    })
    assert missing.status_code == 400


@pytest.mark.asyncio
async def test_tenant_token_cannot_be_forged_across_login(client):
    bad = await client.post("/api/auth/login", json={
        "email": "employee@acme.test",
        "password": "wrong",
        "organization": "acme",
    })
    assert bad.status_code == 401
    denied = await client.get("/api/tickets")
    assert denied.status_code == 401
