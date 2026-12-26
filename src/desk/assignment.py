"""
Deterministic assignment engine.

Permissions, availability, and mandatory qualifications are enforced before
candidates are ranked. The ranking itself is configurable scoring so every
decision can be explained and tested.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, time, timezone
from typing import Optional
from zoneinfo import ZoneInfo

SKILL_RANK = {"beginner": 1, "intermediate": 2, "expert": 3}
DAY_KEYS = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]


@dataclass
class Policy:
    require_mandatory_skills: bool = True
    skill_weight: float = 0.45
    capacity_weight: float = 0.30
    fairness_weight: float = 0.15
    continuity_weight: float = 0.10
    max_workload_percent: int = 100


@dataclass
class AgentCandidate:
    user_id: str
    name: str
    team_id: Optional[str]
    capacity_points: int
    workload_points: int
    timezone: str
    working_hours: dict
    on_call: bool
    clearance: str
    skills: dict  # skill name -> level
    on_pto: bool = False
    recent_assignments: int = 0
    handled_requester_before: bool = False
    active: bool = True


@dataclass
class TicketNeed:
    team_id: Optional[str]
    priority: str
    required_skills: list  # [{"name": "PostgreSQL", "level": "expert"}]
    confidential: bool = False
    requester_id: Optional[str] = None


@dataclass
class CandidateVerdict:
    user_id: str
    name: str
    eligible: bool
    reasons: list = field(default_factory=list)
    score: float = 0.0
    skill_score: float = 0.0
    capacity_percent: float = 0.0
    decision: str = ""


@dataclass
class AssignmentResult:
    selected_user_id: Optional[str]
    selected_name: Optional[str]
    explanation: str
    candidates: list
    escalated: bool = False


def _aware(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt


def is_on_shift(agent: AgentCandidate, now: datetime) -> bool:
    """Return True when the agent is inside configured working hours."""
    now = _aware(now)
    try:
        local = now.astimezone(ZoneInfo(agent.timezone or "UTC"))
    except Exception:
        local = now.astimezone(timezone.utc)
    day = DAY_KEYS[local.weekday()]
    window = (agent.working_hours or {}).get(day)
    if not window:
        return False
    start_s, end_s = window[0], window[1]
    start = time.fromisoformat(start_s)
    end = time.fromisoformat(end_s)
    current = local.timetz().replace(tzinfo=None)
    if start <= end:
        return start <= current <= end
    # Overnight shift, e.g. 22:00-06:00
    return current >= start or current <= end


def workload_percent(agent: AgentCandidate) -> float:
    if agent.capacity_points <= 0:
        return 100.0
    return round((agent.workload_points / agent.capacity_points) * 100, 1)


def _skill_score(agent: AgentCandidate, required: list) -> tuple[float, list]:
    if not required:
        return 70.0, ["no mandatory skills specified"]
    notes = []
    total = 0.0
    for req in required:
        name = req["name"] if isinstance(req, dict) else str(req)
        needed = SKILL_RANK.get((req.get("level") if isinstance(req, dict) else "intermediate"), 2)
        have = SKILL_RANK.get(agent.skills.get(name, ""), 0)
        if have <= 0:
            notes.append(f"missing {name}")
            total += 0
        elif have >= needed:
            notes.append(f"{name} at or above required level")
            total += 100
        else:
            notes.append(f"{name} below required level")
            total += 45
    return total / len(required), notes


def evaluate(
    ticket: TicketNeed,
    agents: list[AgentCandidate],
    now: datetime,
    policy: Optional[Policy] = None,
) -> AssignmentResult:
    """Filter, score, and explain an assignment decision."""
    policy = policy or Policy()
    verdicts: list[CandidateVerdict] = []

    for agent in agents:
        reasons: list[str] = []
        eligible = True

        if not agent.active:
            eligible = False
            reasons.append("inactive")
        if ticket.team_id and agent.team_id != ticket.team_id:
            eligible = False
            reasons.append("not on the responsible team")
        if agent.on_pto:
            eligible = False
            reasons.append("on PTO")
        on_shift = is_on_shift(agent, now)
        urgent = ticket.priority == "critical"
        if not on_shift and not (urgent and agent.on_call):
            eligible = False
            reasons.append("off shift")
        elif not on_shift and urgent and agent.on_call:
            reasons.append("off shift but on call for a critical ticket")
        if ticket.confidential and agent.clearance not in {"confidential", "restricted"}:
            eligible = False
            reasons.append("missing confidential clearance")

        skill_score, skill_notes = _skill_score(agent, ticket.required_skills)
        reasons.extend(skill_notes)
        if policy.require_mandatory_skills and ticket.required_skills:
            missing = []
            for req in ticket.required_skills:
                name = req["name"] if isinstance(req, dict) else str(req)
                needed = SKILL_RANK.get(req.get("level") if isinstance(req, dict) else "intermediate", 2)
                have = SKILL_RANK.get(agent.skills.get(name, ""), 0)
                if have < needed:
                    missing.append(name)
            if missing:
                eligible = False
                reasons.append("below mandatory skill level: " + ", ".join(missing))

        load = workload_percent(agent)
        if load >= policy.max_workload_percent:
            eligible = False
            reasons.append(f"at capacity ({load:.0f}%)")

        capacity_score = max(0.0, 100.0 - load)
        fairness_score = max(0.0, 100.0 - min(agent.recent_assignments, 10) * 10)
        continuity_score = 100.0 if agent.handled_requester_before else 40.0
        score = (
            skill_score * policy.skill_weight
            + capacity_score * policy.capacity_weight
            + fairness_score * policy.fairness_weight
            + continuity_score * policy.continuity_weight
        )

        if not eligible:
            decision = "excluded"
        elif load >= 85:
            decision = "near capacity"
        else:
            decision = "eligible"

        verdicts.append(CandidateVerdict(
            user_id=agent.user_id,
            name=agent.name,
            eligible=eligible,
            reasons=reasons,
            score=round(score, 2) if eligible else 0.0,
            skill_score=round(skill_score, 2),
            capacity_percent=load,
            decision=decision,
        ))

    eligible = [v for v in verdicts if v.eligible]
    eligible.sort(key=lambda v: (-v.score, v.capacity_percent, v.name))

    if not eligible:
        explanation = (
            "No eligible agent is available. Permissions, PTO, shifts, skills, and capacity "
            "were checked first. The ticket should go to the team lead or fallback queue."
        )
        return AssignmentResult(None, None, explanation, [v.__dict__ for v in verdicts], escalated=True)

    winner = eligible[0]
    winner.decision = "selected"
    skill_phrase = "required expertise" if ticket.required_skills else "team membership"
    explanation = (
        f"Assigned to {winner.name} because they have the {skill_phrase}, "
        f"are available to work, and have sufficient capacity "
        f"({winner.capacity_percent:.0f}% current workload) for a {ticket.priority} ticket."
    )
    return AssignmentResult(
        winner.user_id,
        winner.name,
        explanation,
        [v.__dict__ for v in verdicts],
        escalated=False,
    )
