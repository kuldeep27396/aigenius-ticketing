from datetime import datetime, timezone

from src.desk.assignment import AgentCandidate, Policy, TicketNeed, evaluate

NOW = datetime(2026, 12, 26, 15, 0, tzinfo=timezone.utc)
ALL_DAY = {day: ["00:00", "23:59"] for day in ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]}
OFF = {day: ["00:00", "00:01"] for day in ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]}


def agent(name, skills, workload, capacity=20, hours=None, on_pto=False, on_call=False, team="db"):
    return AgentCandidate(
        user_id=name.lower(),
        name=name,
        team_id=team,
        capacity_points=capacity,
        workload_points=workload,
        timezone="UTC",
        working_hours=hours or ALL_DAY,
        on_call=on_call,
        clearance="standard",
        skills=skills,
        on_pto=on_pto,
    )


def test_flagship_database_incident_selects_amit():
    ticket = TicketNeed(
        team_id="db",
        priority="critical",
        required_skills=[{"name": "PostgreSQL", "level": "expert"}, {"name": "Performance", "level": "intermediate"}],
    )
    agents = [
        agent("Rahul", {"PostgreSQL": "expert", "Performance": "expert"}, 18),
        agent("Priya", {"PostgreSQL": "expert", "Performance": "expert"}, 7, on_pto=True),
        agent("Amit", {"PostgreSQL": "expert", "Performance": "expert"}, 8),
        agent("Neha", {"PostgreSQL": "intermediate", "Performance": "intermediate"}, 4),
        agent("Arjun", {"PostgreSQL": "expert", "Performance": "expert"}, 6, hours=OFF),
    ]
    result = evaluate(ticket, agents, NOW, Policy())
    assert result.selected_name == "Amit"
    assert "Amit" in result.explanation
    excluded = {row["name"]: row for row in result.candidates}
    assert excluded["Priya"]["eligible"] is False
    assert excluded["Arjun"]["eligible"] is False
    assert excluded["Neha"]["eligible"] is False
    assert excluded["Amit"]["decision"] == "selected"


def test_no_eligible_agent_escalates():
    ticket = TicketNeed(team_id="db", priority="high", required_skills=[{"name": "PostgreSQL", "level": "expert"}])
    agents = [agent("Priya", {"PostgreSQL": "expert"}, 2, on_pto=True)]
    result = evaluate(ticket, agents, NOW, Policy())
    assert result.selected_user_id is None
    assert result.escalated is True


def test_confidential_ticket_requires_clearance():
    ticket = TicketNeed(team_id="hr", priority="medium", required_skills=[], confidential=True)
    person = agent("Hana", {}, 1, team="hr")
    result = evaluate(ticket, [person], NOW, Policy())
    assert result.escalated is True
