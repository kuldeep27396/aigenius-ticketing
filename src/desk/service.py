"""Application services for the service desk."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional
from uuid import UUID, uuid4

from sqlalchemy import func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from src.config import OPEN_TICKET_STATUSES, settings
from src.desk.assignment import AgentCandidate, Policy, TicketNeed, evaluate, workload_percent
from src.desk.models import (
    AgentProfile, AgentSkill, AssignmentDecision, AssignmentPolicy, KnowledgeArticle,
    Notification, Organization, RequestType, ServiceDesk, Skill, SlaPolicy, Team,
    TicketActivity, TicketAttachment, TicketComment, TimeOff, User, WebhookDelivery,
    WorkflowRule,
)
from src.desk.triage import keyword_triage, llm_triage, similarity
from src.sla.infrastructure.models import TicketModel

ACTIVE_WORK_STATUSES = {
    "created", "triaged", "assigned", "accepted", "in_progress", "reopened", "open",
}
WAITING_STATUSES = {"pending_customer", "pending_vendor", "pending_approval"}


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def aware(value: datetime | None) -> datetime | None:
    """SQLite returns naive datetimes; compare them in UTC."""
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value


def as_uuid(value) -> Optional[UUID]:
    if value is None or value == "":
        return None
    if isinstance(value, UUID):
        return value
    return UUID(str(value))


async def record_activity(session: AsyncSession, ticket: TicketModel, actor_id, action: str, detail: dict) -> None:
    session.add(TicketActivity(
        organization_id=ticket.organization_id,
        ticket_id=ticket.id,
        actor_id=as_uuid(actor_id),
        action=action,
        detail=detail,
    ))


async def notify(session: AsyncSession, org_id, user_id, title: str, body: str, ticket_id=None) -> None:
    if not user_id:
        return
    session.add(Notification(
        organization_id=as_uuid(org_id),
        user_id=as_uuid(user_id),
        title=title,
        body=body,
        ticket_id=as_uuid(ticket_id),
        channel="in_app",
    ))
    # Email is recorded as an outbox notification. Delivery can be wired to SMTP later.
    session.add(Notification(
        organization_id=as_uuid(org_id),
        user_id=as_uuid(user_id),
        title=title,
        body=body,
        ticket_id=as_uuid(ticket_id),
        channel="email",
    ))


async def emit_webhook(session: AsyncSession, org: Organization, event: str, payload: dict) -> None:
    session.add(WebhookDelivery(
        organization_id=org.id,
        event=event,
        payload=payload,
        status="recorded" if not org.webhook_url else "queued",
    ))


async def next_ticket_number(session: AsyncSession, org: Organization) -> int:
    org.ticket_seq += 1
    await session.flush()
    return org.ticket_seq


async def sla_for(session: AsyncSession, org_id, desk_id, priority: str) -> SlaPolicy:
    stmt = select(SlaPolicy).where(
        SlaPolicy.organization_id == as_uuid(org_id),
        SlaPolicy.priority == priority,
    )
    rows = (await session.execute(stmt)).scalars().all()
    desk_match = [row for row in rows if row.desk_id and str(row.desk_id) == str(desk_id)]
    if desk_match:
        return desk_match[0]
    org_match = [row for row in rows if row.desk_id is None]
    if org_match:
        return org_match[0]
    defaults = {
        "critical": (15, 240, 15),
        "high": (60, 480, 30),
        "medium": (240, 1440, 60),
        "low": (480, 2880, 120),
    }
    response, resolution, acceptance = defaults.get(priority, defaults["medium"])
    return SlaPolicy(
        organization_id=as_uuid(org_id),
        priority=priority,
        response_minutes=response,
        resolution_minutes=resolution,
        acceptance_minutes=acceptance,
    )


async def current_workload(session: AsyncSession, org_id, user_id) -> int:
    stmt = select(func.coalesce(func.sum(TicketModel.workload_points), 0)).where(
        TicketModel.organization_id == as_uuid(org_id),
        TicketModel.assignee_id == as_uuid(user_id),
        TicketModel.status.in_(list(ACTIVE_WORK_STATUSES)),
    )
    value = (await session.execute(stmt)).scalar_one()
    return int(value or 0)


async def is_on_pto(session: AsyncSession, user_id, now: datetime) -> bool:
    stmt = select(TimeOff).where(
        TimeOff.user_id == as_uuid(user_id),
        TimeOff.status == "approved",
        TimeOff.starts_at <= now,
        TimeOff.ends_at >= now,
    )
    return (await session.execute(stmt)).scalars().first() is not None


async def load_candidates(session: AsyncSession, org_id, team_id, requester_id, now: datetime) -> list[AgentCandidate]:
    profiles = (await session.execute(
        select(AgentProfile).where(AgentProfile.organization_id == as_uuid(org_id))
    )).scalars().all()
    users = {
        user.id: user
        for user in (await session.execute(
            select(User).where(User.organization_id == as_uuid(org_id))
        )).scalars().all()
    }
    skills = (await session.execute(select(Skill).where(Skill.organization_id == as_uuid(org_id)))).scalars().all()
    skill_names = {skill.id: skill.name for skill in skills}
    agent_skills = (await session.execute(
        select(AgentSkill).where(AgentSkill.organization_id == as_uuid(org_id))
    )).scalars().all()
    skills_by_agent: dict = {}
    for row in agent_skills:
        skills_by_agent.setdefault(row.agent_id, {})[skill_names.get(row.skill_id, "")] = row.level

    candidates = []
    for profile in profiles:
        user = users.get(profile.user_id)
        if not user:
            continue
        recent = (await session.execute(
            select(func.count(TicketModel.id)).where(
                TicketModel.organization_id == as_uuid(org_id),
                TicketModel.assignee_id == profile.user_id,
                TicketModel.created_at >= now - timedelta(days=7),
            )
        )).scalar_one()
        continuity = False
        if requester_id:
            continuity = (await session.execute(
                select(func.count(TicketModel.id)).where(
                    TicketModel.organization_id == as_uuid(org_id),
                    TicketModel.assignee_id == profile.user_id,
                    TicketModel.requester_id == as_uuid(requester_id),
                    TicketModel.status.in_(["resolved", "closed"]),
                )
            )).scalar_one() > 0
        candidates.append(AgentCandidate(
            user_id=str(profile.user_id),
            name=user.name,
            team_id=str(profile.team_id) if profile.team_id else None,
            capacity_points=profile.capacity_points,
            workload_points=await current_workload(session, org_id, profile.user_id),
            timezone=profile.timezone,
            working_hours=profile.working_hours or {},
            on_call=profile.on_call,
            clearance=profile.clearance,
            skills={k: v for k, v in skills_by_agent.get(profile.id, {}).items() if k},
            on_pto=await is_on_pto(session, profile.user_id, now),
            recent_assignments=int(recent or 0),
            handled_requester_before=continuity,
            active=user.active and user.role in {"agent", "manager", "admin"},
        ))
    return candidates


async def policy_for(session: AsyncSession, org_id) -> Policy:
    row = (await session.execute(
        select(AssignmentPolicy).where(AssignmentPolicy.organization_id == as_uuid(org_id))
    )).scalar_one_or_none()
    if not row:
        return Policy()
    return Policy(
        require_mandatory_skills=row.require_mandatory_skills,
        skill_weight=row.skill_weight,
        capacity_weight=row.capacity_weight,
        fairness_weight=row.fairness_weight,
        continuity_weight=row.continuity_weight,
        max_workload_percent=row.max_workload_percent,
    )


async def assign_ticket(session: AsyncSession, ticket: TicketModel, actor_id=None, override_user_id=None, reason: str = "") -> dict:
    now = utcnow()
    org = await session.get(Organization, ticket.organization_id)
    if override_user_id:
        ticket.assignee_id = as_uuid(override_user_id)
        ticket.assignment_state = "assigned"
        ticket.status = "assigned"
        ticket.assignment_explanation = reason or "Manually assigned."
        ticket.accepted_at = None
        policy = await sla_for(session, ticket.organization_id, ticket.desk_id, ticket.priority)
        ticket.acceptance_deadline = now + timedelta(minutes=policy.acceptance_minutes)
        ticket.updated_at = now
        session.add(AssignmentDecision(
            organization_id=ticket.organization_id,
            ticket_id=ticket.id,
            assignee_id=ticket.assignee_id,
            team_id=ticket.team_id,
            strategy="manual",
            explanation=ticket.assignment_explanation,
            candidates=[],
        ))
        await record_activity(session, ticket, actor_id, "assigned", {"assignee_id": str(ticket.assignee_id), "manual": True})
        await notify(session, ticket.organization_id, ticket.assignee_id, f"Ticket #{ticket.number} assigned to you", ticket.assignment_explanation, ticket.id)
        if org:
            await emit_webhook(session, org, "ticket.assigned", {"ticket_id": str(ticket.id), "assignee_id": str(ticket.assignee_id)})
        return {"assignee_id": str(ticket.assignee_id), "explanation": ticket.assignment_explanation, "escalated": False}

    candidates = await load_candidates(session, ticket.organization_id, ticket.team_id, ticket.requester_id, now)
    result = evaluate(
        TicketNeed(
            team_id=str(ticket.team_id) if ticket.team_id else None,
            priority=ticket.priority,
            required_skills=ticket.required_skills or [],
            confidential=bool(ticket.confidential),
            requester_id=str(ticket.requester_id) if ticket.requester_id else None,
        ),
        candidates,
        now,
        await policy_for(session, ticket.organization_id),
    )
    session.add(AssignmentDecision(
        organization_id=ticket.organization_id,
        ticket_id=ticket.id,
        assignee_id=as_uuid(result.selected_user_id),
        team_id=ticket.team_id,
        strategy="scored",
        explanation=result.explanation,
        candidates=result.candidates,
    ))
    ticket.assignment_explanation = result.explanation
    ticket.updated_at = now
    if result.selected_user_id:
        ticket.assignee_id = as_uuid(result.selected_user_id)
        ticket.assignment_state = "assigned"
        ticket.status = "assigned"
        policy = await sla_for(session, ticket.organization_id, ticket.desk_id, ticket.priority)
        ticket.acceptance_deadline = now + timedelta(minutes=policy.acceptance_minutes)
        ticket.accepted_at = None
        await record_activity(session, ticket, actor_id, "assigned", {
            "assignee_id": result.selected_user_id,
            "explanation": result.explanation,
        })
        await notify(
            session, ticket.organization_id, ticket.assignee_id,
            f"Ticket #{ticket.number} assigned to you",
            result.explanation, ticket.id,
        )
    else:
        ticket.assignment_state = "unassigned"
        ticket.status = "triaged"
        team = await session.get(Team, ticket.team_id) if ticket.team_id else None
        lead_id = team.lead_user_id if team else None
        await record_activity(session, ticket, actor_id, "escalated", {"reason": result.explanation})
        await notify(
            session, ticket.organization_id, lead_id,
            f"Ticket #{ticket.number} needs a manual owner",
            result.explanation, ticket.id,
        )
    if org:
        await emit_webhook(session, org, "ticket.assigned", {
            "ticket_id": str(ticket.id),
            "assignee_id": result.selected_user_id,
            "escalated": result.escalated,
        })
    return {
        "assignee_id": result.selected_user_id,
        "assignee_name": result.selected_name,
        "explanation": result.explanation,
        "candidates": result.candidates,
        "escalated": result.escalated,
    }


async def find_duplicate(session: AsyncSession, org_id, subject: str, content: str, exclude_id=None):
    since = utcnow() - timedelta(hours=24)
    rows = (await session.execute(
        select(TicketModel).where(
            TicketModel.organization_id == as_uuid(org_id),
            TicketModel.created_at >= since,
        )
    )).scalars().all()
    best = None
    best_score = 0.0
    needle = f"{subject} {content}"
    for row in rows:
        if exclude_id and row.id == exclude_id:
            continue
        score = similarity(needle, f"{row.subject} {row.content}")
        if score > best_score:
            best = row
            best_score = score
    if best and best_score >= 0.55:
        return best, best_score
    return None, best_score


async def apply_workflows(session: AsyncSession, ticket: TicketModel) -> None:
    rules = (await session.execute(
        select(WorkflowRule).where(
            WorkflowRule.organization_id == ticket.organization_id,
            WorkflowRule.enabled.is_(True),
            WorkflowRule.trigger == "ticket.created",
        )
    )).scalars().all()
    for rule in rules:
        conditions = rule.conditions or {}
        matched = True
        for key, expected in conditions.items():
            actual = getattr(ticket, key, None)
            if str(actual) != str(expected):
                matched = False
                break
        if not matched:
            continue
        for action in rule.actions or []:
            if action == "notify_lead" and ticket.team_id:
                team = await session.get(Team, ticket.team_id)
                if team and team.lead_user_id:
                    await notify(
                        session, ticket.organization_id, team.lead_user_id,
                        f"Workflow: {rule.name}",
                        f"Ticket #{ticket.number} matched {rule.name}.",
                        ticket.id,
                    )
            elif action == "set_high":
                ticket.priority = "high"
        await record_activity(session, ticket, None, "workflow", {"rule": rule.name})


async def create_ticket(session: AsyncSession, org: Organization, requester: User, payload: dict, llm_client=None) -> TicketModel:
    desk = await session.get(ServiceDesk, as_uuid(payload["desk_id"]))
    request_type = await session.get(RequestType, as_uuid(payload["request_type_id"]))
    if not desk or desk.organization_id != org.id:
        raise ValueError("Service desk not found")
    if not request_type or request_type.organization_id != org.id or request_type.desk_id != desk.id:
        raise ValueError("Request type not found")

    custom_fields = payload.get("custom_fields") or {}
    for field in request_type.fields or []:
        visible = True
        condition = field.get("visible_when")
        if condition:
            visible = str(custom_fields.get(condition.get("field"))) == str(condition.get("equals"))
        if visible and field.get("required") and not custom_fields.get(field["key"]):
            raise ValueError(f"{field.get('label') or field['key']} is required")

    now = utcnow()
    number = await next_ticket_number(session, org)
    ticket = TicketModel(
        id=uuid4(),
        external_id=f"{org.slug.upper()}-{number}",
        organization_id=org.id,
        number=number,
        desk_id=desk.id,
        request_type_id=request_type.id,
        requester_id=requester.id,
        team_id=request_type.team_id,
        subject=payload["subject"].strip(),
        content=payload["content"].strip(),
        priority=payload.get("priority") or "medium",
        customer_tier="standard",
        status="created",
        custom_fields=custom_fields,
        workload_points=request_type.workload_points,
        confidential=request_type.confidential,
        required_skills=request_type.required_skills or [],
        category=request_type.category,
        created_at=now,
        updated_at=now,
        assignment_state="unassigned",
    )
    session.add(ticket)
    await session.flush()
    await record_activity(session, ticket, requester.id, "created", {"subject": ticket.subject})

    categories = [request_type.category]
    fallback = keyword_triage(ticket.subject, ticket.content, request_type.category)
    triage = await llm_triage(llm_client, ticket.subject, ticket.content, categories, fallback)
    # Request-type routing stays authoritative; triage can raise priority and add skills.
    if payload.get("priority"):
        ticket.priority = payload["priority"]
    else:
        ticket.priority = triage.priority
    ticket.category = triage.category if triage.category else request_type.category
    ticket.subcategory = triage.subcategory
    ticket.language = triage.language
    ticket.required_skills = triage.required_skills or request_type.required_skills or []
    ticket.ai_recommendation = {
        "category": triage.category,
        "subcategory": triage.subcategory,
        "priority": triage.priority,
        "summary": triage.summary,
        "missing_information": triage.missing_information,
        "confidence": triage.confidence,
        "reasoning": triage.reasoning,
        "source": triage.source,
    }
    if ticket.priority == "critical":
        ticket.workload_points = max(ticket.workload_points, 8)
    ticket.status = "triaged"
    await record_activity(session, ticket, None, "triaged", ticket.ai_recommendation)

    duplicate, score = await find_duplicate(session, org.id, ticket.subject, ticket.content, ticket.id)
    if duplicate:
        ticket.duplicate_of_id = duplicate.id
        await record_activity(session, ticket, None, "duplicate_detected", {
            "duplicate_of": str(duplicate.id),
            "score": round(score, 2),
        })

    policy = await sla_for(session, org.id, desk.id, ticket.priority)
    ticket.response_due_at = now + timedelta(minutes=policy.response_minutes)
    ticket.resolution_due_at = now + timedelta(minutes=policy.resolution_minutes)

    if request_type.requires_approval:
        ticket.status = "pending_approval"
        await record_activity(session, ticket, None, "approval_required", {})
    else:
        await assign_ticket(session, ticket)

    await apply_workflows(session, ticket)
    await emit_webhook(session, org, "ticket.created", {"ticket_id": str(ticket.id), "number": ticket.number})
    return ticket


async def sweep_unaccepted(session: AsyncSession) -> int:
    now = utcnow()
    rows = (await session.execute(
        select(TicketModel).where(
            TicketModel.assignment_state == "assigned",
            TicketModel.acceptance_deadline.is_not(None),
            TicketModel.acceptance_deadline < now,
            TicketModel.status == "assigned",
        )
    )).scalars().all()
    count = 0
    for ticket in rows:
        previous = ticket.assignee_id
        ticket.assignee_id = None
        ticket.assignment_state = "unassigned"
        await record_activity(session, ticket, None, "acceptance_timeout", {"previous_assignee_id": str(previous) if previous else None})
        await assign_ticket(session, ticket)
        if ticket.assignee_id and previous and ticket.assignee_id == previous:
            # Avoid immediately giving it back to the same person who did not accept.
            ticket.assignee_id = None
            ticket.status = "triaged"
            ticket.assignment_state = "unassigned"
            team = await session.get(Team, ticket.team_id) if ticket.team_id else None
            if team and team.lead_user_id:
                await notify(
                    session, ticket.organization_id, team.lead_user_id,
                    f"Ticket #{ticket.number} was not accepted",
                    "The assigned agent did not accept in time. The ticket is in the team queue.",
                    ticket.id,
                )
        count += 1
    return count


def ticket_visible(user: User, ticket: TicketModel) -> bool:
    if ticket.organization_id != user.organization_id:
        return False
    if user.role in {"admin", "manager"}:
        return True
    if user.role == "agent":
        return ticket.assignee_id == user.id or ticket.requester_id == user.id or ticket.assignment_state == "unassigned"
    return ticket.requester_id == user.id


async def search_knowledge(session: AsyncSession, org_id, query: str) -> list[KnowledgeArticle]:
    rows = (await session.execute(
        select(KnowledgeArticle).where(
            KnowledgeArticle.organization_id == as_uuid(org_id),
            KnowledgeArticle.published.is_(True),
        )
    )).scalars().all()
    if not query:
        return rows
    needle = query.lower()
    ranked = []
    for article in rows:
        hay = f"{article.title} {article.body} {' '.join(article.tags or [])}".lower()
        if needle in hay or any(token in hay for token in needle.split()):
            ranked.append(article)
    return ranked


def draft_reply(article_hits: list[KnowledgeArticle], question: str) -> dict:
    if not article_hits:
        return {
            "draft": "I could not find an approved article for this question. An agent should reply.",
            "citations": [],
        }
    citations = []
    parts = []
    for index, article in enumerate(article_hits[:3], start=1):
        snippet = article.body.strip().split("\n")[0][:280]
        parts.append(f"{snippet} [{index}]")
        citations.append({"index": index, "title": article.title, "id": str(article.id)})
    return {
        "draft": " ".join(parts),
        "citations": citations,
        "question": question,
    }


SAFE_UPLOAD_TYPES = {
    "text/plain",
    "text/csv",
    "application/pdf",
    "image/png",
    "image/jpeg",
    "image/gif",
    "image/webp",
    "application/json",
}
SAFE_UPLOAD_EXTENSIONS = {".txt", ".csv", ".pdf", ".png", ".jpg", ".jpeg", ".gif", ".webp", ".json"}


async def save_upload(ticket: TicketModel, filename: str, content: bytes, content_type: str, user_id) -> TicketAttachment:
    import re
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    safe_name = Path(filename).name.replace("\x00", "")
    safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", safe_name)[:120]
    if not safe_name or safe_name in {".", ".."} or Path(safe_name).suffix.lower() not in SAFE_UPLOAD_EXTENSIONS:
        raise ValueError("Invalid file name")
    attachment_id = uuid4()
    upload_root = settings.upload_dir.resolve()
    path = (upload_root / f"{attachment_id}_{safe_name}").resolve()
    if not str(path).startswith(str(upload_root)):
        raise ValueError("Invalid file path")
    path.write_bytes(content)
    return TicketAttachment(
        id=attachment_id,
        organization_id=ticket.organization_id,
        ticket_id=ticket.id,
        uploaded_by=as_uuid(user_id),
        filename=safe_name,
        content_type=content_type or "application/octet-stream",
        size_bytes=len(content),
        storage_path=str(path),
    )
