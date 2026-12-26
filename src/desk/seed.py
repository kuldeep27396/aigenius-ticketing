"""Seed a usable demo organization so a new install can be tried immediately."""

from datetime import datetime, timedelta, timezone
from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.desk.auth import hash_password
from src.desk.models import (
    AgentProfile, AgentSkill, AssignmentPolicy, KnowledgeArticle, Organization,
    RequestType, ServiceDesk, Skill, SlaPolicy, Team, TimeOff, User, WorkflowRule,
)
from src.sla.infrastructure.models import TicketModel

DEMO_PASSWORD = "demo123"

ALL_DAY = {day: ["00:00", "23:59"] for day in ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]}
OFF_SHIFT = {day: ["00:00", "00:01"] for day in ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]}


def _user(org_id, email, name, role) -> User:
    return User(
        id=uuid4(),
        organization_id=org_id,
        email=email,
        name=name,
        password_hash=hash_password(DEMO_PASSWORD),
        role=role,
    )


async def seed_if_empty(session: AsyncSession) -> None:
    existing = (await session.execute(select(Organization).limit(1))).scalar_one_or_none()
    if existing:
        return
    await seed_demo(session)


async def seed_demo(session: AsyncSession) -> Organization:
    org = Organization(id=uuid4(), name="Acme Corporation", slug="acme", ticket_seq=1000, ai_mode="assisted")
    session.add(org)
    await session.flush()

    admin = _user(org.id, "admin@acme.test", "Avery Admin", "admin")
    manager = _user(org.id, "manager@acme.test", "Morgan Manager", "manager")
    requester = _user(org.id, "employee@acme.test", "Eden Employee", "requester")
    rahul = _user(org.id, "rahul@acme.test", "Rahul", "agent")
    priya = _user(org.id, "priya@acme.test", "Priya", "agent")
    amit = _user(org.id, "amit@acme.test", "Amit", "agent")
    neha = _user(org.id, "neha@acme.test", "Neha", "agent")
    arjun = _user(org.id, "arjun@acme.test", "Arjun", "agent")
    hr_agent = _user(org.id, "hana@acme.test", "Hana HR", "agent")
    session.add_all([admin, manager, requester, rahul, priya, amit, neha, arjun, hr_agent])
    await session.flush()

    db_team = Team(id=uuid4(), organization_id=org.id, name="Database Engineering", lead_user_id=manager.id)
    it_team = Team(id=uuid4(), organization_id=org.id, name="IT Support", lead_user_id=manager.id, fallback_queue=True)
    hr_team = Team(id=uuid4(), organization_id=org.id, name="People Operations", lead_user_id=manager.id)
    session.add_all([db_team, it_team, hr_team])
    await session.flush()

    skill_specs = ["PostgreSQL", "Performance", "Networking", "Identity", "Hardware", "Payroll", "HR Operations"]
    skills = {}
    for name in skill_specs:
        skill = Skill(id=uuid4(), organization_id=org.id, name=name)
        skills[name] = skill
        session.add(skill)
    await session.flush()

    def profile(user, team, capacity, hours, on_call=False, clearance="standard"):
        return AgentProfile(
            id=uuid4(),
            organization_id=org.id,
            user_id=user.id,
            team_id=team.id,
            capacity_points=capacity,
            timezone="UTC",
            working_hours=hours,
            on_call=on_call,
            clearance=clearance,
        )

    # Capacities are set so the flagship scenario lands on Amit:
    # Rahul is near capacity, Priya is on PTO, Arjun is off shift, Neha is intermediate.
    profiles = {
        "rahul": profile(rahul, db_team, 20, ALL_DAY),
        "priya": profile(priya, db_team, 20, ALL_DAY),
        "amit": profile(amit, db_team, 20, ALL_DAY, on_call=True),
        "neha": profile(neha, db_team, 20, ALL_DAY),
        "arjun": profile(arjun, db_team, 20, OFF_SHIFT, on_call=False),
        "hana": profile(hr_agent, hr_team, 16, ALL_DAY, clearance="confidential"),
        "manager": profile(manager, it_team, 12, ALL_DAY),
    }
    session.add_all(profiles.values())
    await session.flush()

    def add_skill(profile_key, skill_name, level):
        session.add(AgentSkill(
            organization_id=org.id,
            agent_id=profiles[profile_key].id,
            skill_id=skills[skill_name].id,
            level=level,
        ))

    for key in ["rahul", "priya", "amit", "arjun"]:
        add_skill(key, "PostgreSQL", "expert")
        add_skill(key, "Performance", "expert")
    add_skill("neha", "PostgreSQL", "intermediate")
    add_skill("neha", "Performance", "intermediate")
    add_skill("hana", "Payroll", "expert")
    add_skill("hana", "HR Operations", "expert")
    add_skill("manager", "Networking", "intermediate")
    add_skill("manager", "Identity", "intermediate")

    now = datetime.now(timezone.utc)
    session.add(TimeOff(
        organization_id=org.id,
        user_id=priya.id,
        starts_at=now - timedelta(days=1),
        ends_at=now + timedelta(days=3),
        reason="PTO",
        status="approved",
    ))

    # Existing workload: Rahul 18/20 = 90%, Amit 8/20 = 40%, Neha 4/20 = 20%.
    session.add(TicketModel(
        id=uuid4(), external_id="ACME-0901", organization_id=org.id, number=901,
        requester_id=requester.id, assignee_id=rahul.id, team_id=db_team.id,
        subject="Replica lag investigation", content="Standing investigation of replica lag.",
        priority="high", status="in_progress", assignment_state="accepted",
        workload_points=18, category="Database", created_at=now, updated_at=now,
    ))
    session.add(TicketModel(
        id=uuid4(), external_id="ACME-0902", organization_id=org.id, number=902,
        requester_id=requester.id, assignee_id=amit.id, team_id=db_team.id,
        subject="Index review", content="Review unused indexes.",
        priority="medium", status="in_progress", assignment_state="accepted",
        workload_points=8, category="Database", created_at=now, updated_at=now,
    ))
    session.add(TicketModel(
        id=uuid4(), external_id="ACME-0903", organization_id=org.id, number=903,
        requester_id=requester.id, assignee_id=neha.id, team_id=db_team.id,
        subject="Slow report query", content="A reporting query is slower than usual.",
        priority="low", status="in_progress", assignment_state="accepted",
        workload_points=4, category="Database", created_at=now, updated_at=now,
    ))
    session.add(TicketModel(
        id=uuid4(), external_id="ACME-0904", organization_id=org.id, number=904,
        requester_id=requester.id, assignee_id=priya.id, team_id=db_team.id,
        subject="Checkout query timeout", content="Checkout queries time out during peak traffic.",
        priority="high", status="in_progress", assignment_state="accepted",
        workload_points=5, category="Database", created_at=now, updated_at=now,
        resolution_due_at=now + timedelta(hours=6),
        required_skills=[{"name": "PostgreSQL", "level": "expert"}],
    ))

    desks = {}
    desk_defs = [
        ("IT Support", "it", "it", "Laptops, access, networks, and production systems."),
        ("Human Resources", "hr", "hr", "Payroll, leave, and onboarding."),
        ("Supply Chain", "supply", "supply", "Shipments, inventory, and vendors."),
        ("Customer Support", "support", "support", "Customer technical issues, billing, and product questions."),
        ("Finance", "finance", "finance", "Reimbursements, invoices, and payment disputes."),
        ("Facilities", "facilities", "facilities", "Buildings, floors, and equipment."),
    ]
    for name, slug, template, description in desk_defs:
        desk = ServiceDesk(id=uuid4(), organization_id=org.id, name=name, slug=slug, template=template, description=description)
        desks[slug] = desk
        session.add(desk)
    await session.flush()

    request_types = [
        (desks["it"], "Database incident", "Database", db_team.id, 8, [{"name": "PostgreSQL", "level": "expert"}], False, False, [
            {"key": "system", "label": "System", "type": "text", "required": True},
            {"key": "environment", "label": "Environment", "type": "select", "required": True, "options": ["production", "staging"]},
        ]),
        (desks["it"], "Laptop issues", "Hardware", it_team.id, 2, [{"name": "Hardware", "level": "beginner"}], False, False, [
            {"key": "device_id", "label": "Device ID", "type": "text", "required": True},
            {"key": "os", "label": "Operating system", "type": "select", "required": True, "options": ["macOS", "Windows", "Linux"]},
            {"key": "software_version", "label": "Software version", "type": "text", "required": False, "visible_when": {"field": "os", "equals": "macOS"}},
        ]),
        (desks["it"], "Software access", "Access", it_team.id, 2, [{"name": "Identity", "level": "beginner"}], False, False, [
            {"key": "application", "label": "Application", "type": "text", "required": True},
        ]),
        (desks["it"], "Network problems", "Network", it_team.id, 5, [{"name": "Networking", "level": "intermediate"}], False, False, [
            {"key": "location", "label": "Location", "type": "text", "required": False},
        ]),
        (desks["hr"], "Payroll", "Payroll", hr_team.id, 5, [{"name": "Payroll", "level": "intermediate"}], True, True, [
            {"key": "employee_id", "label": "Employee ID", "type": "text", "required": True},
            {"key": "department", "label": "Department", "type": "text", "required": True},
        ]),
        (desks["hr"], "Leave requests", "Leave", hr_team.id, 2, [{"name": "HR Operations", "level": "beginner"}], False, True, [
            {"key": "employee_id", "label": "Employee ID", "type": "text", "required": True},
            {"key": "start_date", "label": "Start date", "type": "date", "required": True},
        ]),
        (desks["hr"], "Employee onboarding", "Onboarding", hr_team.id, 5, [{"name": "HR Operations", "level": "intermediate"}], False, False, [
            {"key": "employee_id", "label": "Employee ID", "type": "text", "required": True},
            {"key": "joining_date", "label": "Joining date", "type": "date", "required": True},
        ]),
        (desks["supply"], "Shipment delays", "Shipping", it_team.id, 5, [], False, False, [
            {"key": "shipment_id", "label": "Shipment ID", "type": "text", "required": True},
            {"key": "warehouse", "label": "Warehouse", "type": "text", "required": True},
            {"key": "vendor", "label": "Vendor", "type": "text", "required": False},
            {"key": "expected_delivery", "label": "Expected delivery", "type": "date", "required": False},
        ]),
        (desks["support"], "Technical issues", "Product", it_team.id, 2, [], False, False, [
            {"key": "customer_id", "label": "Customer ID", "type": "text", "required": True},
            {"key": "product", "label": "Product", "type": "text", "required": True},
        ]),
        (desks["support"], "Billing", "Billing", it_team.id, 2, [], False, False, [
            {"key": "customer_id", "label": "Customer ID", "type": "text", "required": True},
            {"key": "subscription", "label": "Subscription", "type": "text", "required": False},
        ]),
        (desks["finance"], "Invoice processing", "Billing", it_team.id, 2, [], False, False, [
            {"key": "invoice_number", "label": "Invoice number", "type": "text", "required": True},
            {"key": "amount", "label": "Amount", "type": "text", "required": True},
            {"key": "currency", "label": "Currency", "type": "select", "required": True, "options": ["USD", "EUR", "INR"]},
        ]),
        (desks["facilities"], "Equipment issue", "Facilities", it_team.id, 2, [], False, False, [
            {"key": "building", "label": "Building", "type": "text", "required": True},
            {"key": "floor", "label": "Floor", "type": "text", "required": True},
            {"key": "equipment", "label": "Equipment", "type": "text", "required": False},
        ]),
    ]
    for desk, name, category, team_id, points, req_skills, confidential, approval, fields in request_types:
        session.add(RequestType(
            organization_id=org.id,
            desk_id=desk.id,
            name=name,
            category=category,
            team_id=team_id,
            workload_points=points,
            required_skills=req_skills,
            confidential=confidential,
            requires_approval=approval,
            fields=fields,
        ))

    for priority, response, resolution, acceptance in [
        ("critical", 15, 240, 15),
        ("high", 60, 480, 30),
        ("medium", 240, 1440, 60),
        ("low", 480, 2880, 120),
    ]:
        session.add(SlaPolicy(
            organization_id=org.id, priority=priority,
            response_minutes=response, resolution_minutes=resolution, acceptance_minutes=acceptance,
        ))

    session.add(AssignmentPolicy(organization_id=org.id))
    session.add(WorkflowRule(
        organization_id=org.id,
        name="Critical database incidents notify the lead",
        trigger="ticket.created",
        conditions={"category": "Database", "priority": "critical"},
        actions=["notify_lead"],
    ))
    session.add(KnowledgeArticle(
        organization_id=org.id,
        desk_id=desks["it"].id,
        title="Configure VPN on macOS",
        body="Open System Settings, choose VPN, and add the company profile supplied by IT. Restart the Mac after the profile is installed. If the tunnel fails, confirm you are on the corporate identity provider and retry.",
        tags=["vpn", "macos", "network"],
    ))
    session.add(KnowledgeArticle(
        organization_id=org.id,
        desk_id=desks["it"].id,
        title="Reset a forgotten password",
        body="Use the self-service reset page. If MFA is unavailable, raise a Software access request and an agent will verify your identity.",
        tags=["password", "access"],
    ))
    await session.flush()
    return org
