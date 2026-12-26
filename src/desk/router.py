"""HTTP API for the service desk."""

from datetime import datetime, timedelta, timezone
from typing import Optional
from uuid import UUID

from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from src.desk.auth import (
    SESSION_COOKIE,
    create_token,
    decode_token,
    hash_password,
    session_cookie_params,
    token_from_request,
    verify_password_or_dummy,
)
from src.desk.models import (
    AgentProfile, AgentSkill, AssignmentPolicy, KnowledgeArticle, Notification,
    Organization, RequestType, ServiceDesk, Skill, SlaPolicy, Team, TicketActivity,
    TicketAttachment, TicketComment, TimeOff, User, WorkflowRule,
)
from src.desk.serialize import ticket_out, user_out
from src.desk.service import (
    assign_ticket, create_ticket, current_workload, draft_reply, is_on_pto,
    notify, record_activity, save_upload, search_knowledge, ticket_visible, utcnow,
)
from src.desk.triage import keyword_triage
from src.config import settings
from src.infrastructure.database import get_session
from src.shared.api.security import (
    enforce_login_rate_limit, require_cron_secret, require_ingest_token,
)
from src.sla.infrastructure.models import TicketModel

router = APIRouter(prefix="/api", tags=["Service Desk"])


class LoginRequest(BaseModel):
    email: str = Field(min_length=3, max_length=320)
    password: str = Field(min_length=1, max_length=200)
    organization: str = Field(default="acme", min_length=1, max_length=80)


class TicketCreateRequest(BaseModel):
    desk_id: str
    request_type_id: str
    subject: str = Field(min_length=3, max_length=300)
    content: str = Field(min_length=3, max_length=20000)
    priority: Optional[str] = None
    custom_fields: dict = Field(default_factory=dict)


class CommentRequest(BaseModel):
    body: str = Field(min_length=1, max_length=10000)
    visibility: str = "public"


class TransitionRequest(BaseModel):
    status: str
    resolution_summary: Optional[str] = None


class AssignRequest(BaseModel):
    assignee_id: Optional[str] = None
    reason: str = ""


class FeedbackRequest(BaseModel):
    score: int = Field(ge=1, le=5)


class TimeOffRequest(BaseModel):
    user_id: Optional[str] = None
    starts_at: datetime
    ends_at: datetime
    reason: str = "PTO"


class UserCreateRequest(BaseModel):
    email: str
    name: str
    role: str
    password: str = Field(min_length=8, max_length=200)


class DeskCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    slug: str = Field(pattern=r"^[a-z0-9-]{1,80}$")
    description: str = ""
    template: str = "custom"


class RequestTypeCreateRequest(BaseModel):
    desk_id: str
    name: str
    category: str = "General"
    team_id: Optional[str] = None
    workload_points: int = 2
    required_skills: list = Field(default_factory=list)
    confidential: bool = False
    requires_approval: bool = False
    fields: list = Field(default_factory=list)


class KnowledgeCreateRequest(BaseModel):
    title: str
    body: str
    tags: list = Field(default_factory=list)
    desk_id: Optional[str] = None


class EmailInboundRequest(BaseModel):
    from_email: str
    subject: str
    body: str
    organization: str = "acme"
    desk_slug: str = "it"
    request_type: Optional[str] = None
    in_reply_to_ticket: Optional[str] = None


async def current_user(request: Request, session: AsyncSession = Depends(get_session)) -> User:
    token = token_from_request(request)
    if not token:
        raise HTTPException(status_code=401, detail="Sign in required")
    payload = decode_token(token)
    if not payload:
        raise HTTPException(status_code=401, detail="Session expired")
    try:
        user = await session.get(User, UUID(payload["sub"]))
    except ValueError:
        raise HTTPException(status_code=401, detail="Session expired")
    if not user or not user.active:
        raise HTTPException(status_code=401, detail="Account unavailable")
    if str(user.organization_id) != str(payload.get("org")):
        raise HTTPException(status_code=401, detail="Session expired")
    return user


def require_roles(user: User, *roles: str) -> None:
    if user.role not in roles:
        raise HTTPException(status_code=403, detail="You do not have access to this action")


def parse_uuid(value: str, detail: str = "Not found") -> UUID:
    try:
        return UUID(value)
    except ValueError:
        raise HTTPException(status_code=404, detail=detail) from None


async def load_ticket(session: AsyncSession, user: User, ticket_id: str) -> TicketModel:
    ticket = None
    try:
        ticket = await session.get(TicketModel, UUID(ticket_id))
        if ticket and ticket.organization_id != user.organization_id:
            ticket = None
    except ValueError:
        ticket = None
    if ticket is None:
        ticket = (await session.execute(
            select(TicketModel).where(
                TicketModel.organization_id == user.organization_id,
                TicketModel.external_id == ticket_id,
            )
        )).scalar_one_or_none()
    if ticket is None and ticket_id.isdigit():
        ticket = (await session.execute(
            select(TicketModel).where(
                TicketModel.organization_id == user.organization_id,
                TicketModel.number == int(ticket_id),
            )
        )).scalar_one_or_none()
    if not ticket or not ticket_visible(user, ticket):
        raise HTTPException(status_code=404, detail="Ticket not found")
    if ticket.confidential and user.role == "requester" and ticket.requester_id != user.id:
        raise HTTPException(status_code=404, detail="Ticket not found")
    if ticket.confidential and user.role == "agent":
        profile = (await session.execute(select(AgentProfile).where(AgentProfile.user_id == user.id))).scalar_one_or_none()
        if not profile or profile.clearance not in {"confidential", "restricted"}:
            if ticket.assignee_id != user.id:
                raise HTTPException(status_code=403, detail="This request is confidential")
    return ticket


@router.post("/auth/login")
async def login(payload: LoginRequest, request: Request, session: AsyncSession = Depends(get_session)):
    email = payload.email.strip().lower()
    enforce_login_rate_limit(request, email)
    org = (await session.execute(select(Organization).where(Organization.slug == payload.organization.strip().lower()))).scalar_one_or_none()
    if not org:
        verify_password_or_dummy(payload.password, None)
        raise HTTPException(status_code=401, detail="Invalid email or password")
    if "@" not in email or len(payload.password) < 1:
        verify_password_or_dummy(payload.password, None)
        raise HTTPException(status_code=401, detail="Invalid email or password")
    user = (await session.execute(
        select(User).where(User.organization_id == org.id, User.email == email)
    )).scalar_one_or_none()
    if not user or not user.active or not verify_password_or_dummy(payload.password, user.password_hash):
        raise HTTPException(status_code=401, detail="Invalid email or password")
    token = create_token(user.id, org.id, user.role, user.email)
    response = JSONResponse({
        "token": token,
        "user": user_out(user),
        "organization": {"id": str(org.id), "name": org.name, "slug": org.slug, "ai_mode": org.ai_mode},
    })
    response.set_cookie(value=token, **session_cookie_params())
    return response


@router.post("/auth/logout")
async def logout():
    response = JSONResponse({"ok": True})
    response.delete_cookie(SESSION_COOKIE, path="/")
    return response


@router.get("/auth/me")
async def me(user: User = Depends(current_user), session: AsyncSession = Depends(get_session)):
    org = await session.get(Organization, user.organization_id)
    profile = (await session.execute(select(AgentProfile).where(AgentProfile.user_id == user.id))).scalar_one_or_none()
    workload = await current_workload(session, user.organization_id, user.id) if profile else 0
    return {
        "user": user_out(user),
        "organization": {"id": str(org.id), "name": org.name, "slug": org.slug, "ai_mode": org.ai_mode},
        "agent": None if not profile else {
            "team_id": str(profile.team_id) if profile.team_id else None,
            "capacity_points": profile.capacity_points,
            "workload_points": workload,
            "workload_percent": round((workload / profile.capacity_points) * 100, 1) if profile.capacity_points else 0,
            "on_call": profile.on_call,
            "timezone": profile.timezone,
        },
    }


@router.get("/desks")
async def list_desks(user: User = Depends(current_user), session: AsyncSession = Depends(get_session)):
    desks = (await session.execute(
        select(ServiceDesk).where(ServiceDesk.organization_id == user.organization_id)
    )).scalars().all()
    types = (await session.execute(
        select(RequestType).where(RequestType.organization_id == user.organization_id)
    )).scalars().all()
    by_desk = {}
    for item in types:
        by_desk.setdefault(str(item.desk_id), []).append({
            "id": str(item.id),
            "name": item.name,
            "category": item.category,
            "fields": item.fields or [],
            "requires_approval": item.requires_approval,
            "confidential": item.confidential,
        })
    return [{
        "id": str(desk.id),
        "name": desk.name,
        "slug": desk.slug,
        "description": desk.description,
        "template": desk.template,
        "request_types": by_desk.get(str(desk.id), []),
    } for desk in desks]


@router.get("/tickets")
async def list_tickets(
    view: str = Query("mine"),
    user: User = Depends(current_user),
    session: AsyncSession = Depends(get_session),
):
    stmt = select(TicketModel).where(TicketModel.organization_id == user.organization_id)
    if user.role == "requester" or view == "mine" and user.role == "requester":
        stmt = stmt.where(TicketModel.requester_id == user.id)
    elif view == "assigned":
        stmt = stmt.where(TicketModel.assignee_id == user.id)
    elif view == "unassigned":
        stmt = stmt.where(TicketModel.assignment_state == "unassigned")
    elif view == "critical":
        stmt = stmt.where(TicketModel.priority == "critical")
    elif view == "pending":
        stmt = stmt.where(TicketModel.status.in_(["pending_customer", "pending_vendor", "pending_approval"]))
    elif view == "queue":
        profile = (await session.execute(select(AgentProfile).where(AgentProfile.user_id == user.id))).scalar_one_or_none()
        if profile and profile.team_id and user.role == "agent":
            stmt = stmt.where(TicketModel.team_id == profile.team_id)
    rows = (await session.execute(stmt.order_by(TicketModel.created_at.desc()))).scalars().all()
    visible = [ticket_out(row) for row in rows if ticket_visible(user, row)]
    if user.role == "agent":
        profile = (await session.execute(select(AgentProfile).where(AgentProfile.user_id == user.id))).scalar_one_or_none()
        if not profile or profile.clearance not in {"confidential", "restricted"}:
            visible = [row for row in visible if not row["confidential"] or row["assignee_id"] == str(user.id)]
    return visible


@router.post("/tickets")
async def create_ticket_endpoint(
    payload: TicketCreateRequest,
    request: Request,
    user: User = Depends(current_user),
    session: AsyncSession = Depends(get_session),
):
    org = await session.get(Organization, user.organization_id)
    llm = getattr(request.app.state, "llm_client", None)
    if payload.priority and payload.priority not in {"critical", "high", "medium", "low"}:
        raise HTTPException(status_code=400, detail="Priority must be critical, high, medium, or low")
    try:
        ticket = await create_ticket(session, org, user, payload.model_dump(), llm_client=llm)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return ticket_out(ticket)


async def ticket_detail(session: AsyncSession, user: User, ticket: TicketModel) -> dict:
    comments = (await session.execute(
        select(TicketComment).where(TicketComment.ticket_id == ticket.id).order_by(TicketComment.created_at)
    )).scalars().all()
    if user.role == "requester":
        comments = [c for c in comments if c.visibility == "public"]
    activity = (await session.execute(
        select(TicketActivity).where(TicketActivity.ticket_id == ticket.id).order_by(TicketActivity.created_at)
    )).scalars().all()
    attachments = (await session.execute(
        select(TicketAttachment).where(TicketAttachment.ticket_id == ticket.id)
    )).scalars().all()
    users = {
        str(row.id): row.name
        for row in (await session.execute(select(User).where(User.organization_id == user.organization_id))).scalars().all()
    }
    return ticket_out(ticket, {
        "requester_name": users.get(str(ticket.requester_id)),
        "assignee_name": users.get(str(ticket.assignee_id)),
        "comments": [{
            "id": str(c.id),
            "body": c.body,
            "visibility": c.visibility,
            "author_name": users.get(str(c.author_id), "System"),
            "created_at": c.created_at.isoformat(),
        } for c in comments],
        "activity": [{
            "id": str(a.id),
            "action": a.action,
            "detail": a.detail,
            "created_at": a.created_at.isoformat(),
        } for a in activity],
        "attachments": [{
            "id": str(a.id),
            "filename": a.filename,
            "size_bytes": a.size_bytes,
        } for a in attachments],
    })


@router.get("/tickets/{ticket_id}")
async def get_ticket(ticket_id: str, user: User = Depends(current_user), session: AsyncSession = Depends(get_session)):
    ticket = await load_ticket(session, user, ticket_id)
    return await ticket_detail(session, user, ticket)


@router.post("/tickets/{ticket_id}/comments")
async def add_comment(
    ticket_id: str,
    payload: CommentRequest,
    user: User = Depends(current_user),
    session: AsyncSession = Depends(get_session),
):
    ticket = await load_ticket(session, user, ticket_id)
    visibility = payload.visibility if user.role != "requester" else "public"
    if visibility not in {"public", "internal"}:
        raise HTTPException(status_code=400, detail="Visibility must be public or internal")
    session.add(TicketComment(
        organization_id=user.organization_id,
        ticket_id=ticket.id,
        author_id=user.id,
        body=payload.body,
        visibility=visibility,
    ))
    if visibility == "public" and user.role != "requester" and ticket.first_response_at is None:
        ticket.first_response_at = utcnow()
    if user.role == "requester" and ticket.status == "pending_customer":
        ticket.status = "in_progress"
    ticket.updated_at = utcnow()
    await record_activity(session, ticket, user.id, "commented", {"visibility": visibility})
    if user.role == "requester" and ticket.assignee_id:
        await notify(session, user.organization_id, ticket.assignee_id, f"Reply on #{ticket.number}", payload.body[:180], ticket.id)
    elif visibility == "public" and ticket.requester_id:
        await notify(session, user.organization_id, ticket.requester_id, f"Update on #{ticket.number}", payload.body[:180], ticket.id)
    await session.flush()
    return await ticket_detail(session, user, ticket)


@router.post("/tickets/{ticket_id}/accept")
async def accept_ticket(ticket_id: str, user: User = Depends(current_user), session: AsyncSession = Depends(get_session)):
    require_roles(user, "agent", "manager", "admin")
    ticket = await load_ticket(session, user, ticket_id)
    if ticket.assignee_id != user.id and user.role == "agent":
        raise HTTPException(status_code=403, detail="Only the assigned agent can accept this ticket")
    ticket.assignee_id = user.id
    ticket.assignment_state = "accepted"
    ticket.status = "accepted"
    ticket.accepted_at = utcnow()
    ticket.updated_at = utcnow()
    await record_activity(session, ticket, user.id, "accepted", {})
    return ticket_out(ticket)


@router.post("/tickets/{ticket_id}/transition")
async def transition_ticket(
    ticket_id: str,
    payload: TransitionRequest,
    user: User = Depends(current_user),
    session: AsyncSession = Depends(get_session),
):
    ticket = await load_ticket(session, user, ticket_id)
    allowed = {
        "in_progress", "pending_customer", "pending_vendor", "pending_approval",
        "resolved", "closed", "reopened",
    }
    if payload.status not in allowed:
        raise HTTPException(status_code=400, detail="Unsupported status")
    if user.role == "requester" and payload.status not in {"reopened", "closed"}:
        raise HTTPException(status_code=403, detail="Requesters can close or reopen their tickets")
    if user.role == "requester" and ticket.requester_id != user.id:
        raise HTTPException(status_code=403, detail="Not your ticket")
    previous = ticket.status
    ticket.status = payload.status
    ticket.updated_at = utcnow()
    if payload.status == "resolved":
        ticket.resolved_at = utcnow()
        ticket.resolution_summary = payload.resolution_summary or ticket.resolution_summary
        ticket.assignment_state = "accepted"
    if payload.status == "closed":
        ticket.closed_at = utcnow()
    if payload.status == "reopened":
        ticket.resolved_at = None
        ticket.assignment_state = "unassigned"
        ticket.assignee_id = None
        await assign_ticket(session, ticket, actor_id=user.id)
    await record_activity(session, ticket, user.id, "status_changed", {"from": previous, "to": payload.status})
    return ticket_out(ticket)


@router.post("/tickets/{ticket_id}/assign")
async def assign_endpoint(
    ticket_id: str,
    payload: AssignRequest,
    user: User = Depends(current_user),
    session: AsyncSession = Depends(get_session),
):
    require_roles(user, "agent", "manager", "admin")
    ticket = await load_ticket(session, user, ticket_id)
    result = await assign_ticket(
        session, ticket, actor_id=user.id,
        override_user_id=payload.assignee_id,
        reason=payload.reason,
    )
    return {"ticket": ticket_out(ticket), "decision": result}


@router.post("/tickets/{ticket_id}/feedback")
async def feedback(
    ticket_id: str,
    payload: FeedbackRequest,
    user: User = Depends(current_user),
    session: AsyncSession = Depends(get_session),
):
    ticket = await load_ticket(session, user, ticket_id)
    if ticket.requester_id != user.id:
        raise HTTPException(status_code=403, detail="Only the requester can leave feedback")
    ticket.satisfaction_score = payload.score
    await record_activity(session, ticket, user.id, "feedback", {"score": payload.score})
    return ticket_out(ticket)


@router.post("/tickets/{ticket_id}/attachments")
async def upload_attachment(
    ticket_id: str,
    file: UploadFile = File(...),
    user: User = Depends(current_user),
    session: AsyncSession = Depends(get_session),
):
    ticket = await load_ticket(session, user, ticket_id)
    content = await file.read()
    if len(content) > 5_000_000:
        raise HTTPException(status_code=400, detail="Attachments must be 5 MB or smaller")
    from src.desk.service import SAFE_UPLOAD_EXTENSIONS, SAFE_UPLOAD_TYPES
    from pathlib import Path as FilePath
    content_type = file.content_type or "application/octet-stream"
    suffix = FilePath(file.filename or "").suffix.lower()
    if content_type not in SAFE_UPLOAD_TYPES or suffix not in SAFE_UPLOAD_EXTENSIONS:
        raise HTTPException(status_code=400, detail="That file type is not allowed")
    try:
        attachment = await save_upload(ticket, file.filename or "upload.bin", content, content_type, user.id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    session.add(attachment)
    await record_activity(session, ticket, user.id, "attachment_added", {"filename": attachment.filename})
    return {"id": str(attachment.id), "filename": attachment.filename}


@router.get("/attachments/{attachment_id}")
async def download_attachment(attachment_id: str, user: User = Depends(current_user), session: AsyncSession = Depends(get_session)):
    attachment = await session.get(TicketAttachment, parse_uuid(attachment_id, "Attachment not found"))
    if not attachment or attachment.organization_id != user.organization_id:
        raise HTTPException(status_code=404, detail="Attachment not found")
    await load_ticket(session, user, str(attachment.ticket_id))
    from pathlib import Path
    stored = Path(attachment.storage_path).resolve()
    upload_root = Path(settings.upload_dir).resolve()
    if not str(stored).startswith(str(upload_root)) or not stored.exists():
        raise HTTPException(status_code=404, detail="Attachment not found")
    return FileResponse(stored, filename=attachment.filename, media_type=attachment.content_type)


@router.get("/notifications")
async def list_notifications(user: User = Depends(current_user), session: AsyncSession = Depends(get_session)):
    rows = (await session.execute(
        select(Notification).where(
            Notification.user_id == user.id,
            Notification.channel == "in_app",
        ).order_by(Notification.created_at.desc())
    )).scalars().all()
    return [{
        "id": str(row.id),
        "title": row.title,
        "body": row.body,
        "ticket_id": str(row.ticket_id) if row.ticket_id else None,
        "read": row.read,
        "created_at": row.created_at.isoformat(),
    } for row in rows]


@router.post("/notifications/{notification_id}/read")
async def read_notification(notification_id: str, user: User = Depends(current_user), session: AsyncSession = Depends(get_session)):
    row = await session.get(Notification, parse_uuid(notification_id, "Notification not found"))
    if not row or row.user_id != user.id:
        raise HTTPException(status_code=404, detail="Notification not found")
    row.read = True
    return {"ok": True}


@router.get("/knowledge")
async def knowledge(q: str = "", user: User = Depends(current_user), session: AsyncSession = Depends(get_session)):
    rows = await search_knowledge(session, user.organization_id, q)
    return [{"id": str(row.id), "title": row.title, "body": row.body, "tags": row.tags} for row in rows]


@router.post("/knowledge")
async def create_article(payload: KnowledgeCreateRequest, user: User = Depends(current_user), session: AsyncSession = Depends(get_session)):
    require_roles(user, "admin", "manager")
    article = KnowledgeArticle(
        organization_id=user.organization_id,
        desk_id=UUID(payload.desk_id) if payload.desk_id else None,
        title=payload.title,
        body=payload.body,
        tags=payload.tags,
        published=True,
    )
    session.add(article)
    await session.flush()
    return {"id": str(article.id)}


@router.post("/knowledge/draft")
async def knowledge_draft(payload: dict, user: User = Depends(current_user), session: AsyncSession = Depends(get_session)):
    require_roles(user, "agent", "manager", "admin")
    hits = await search_knowledge(session, user.organization_id, payload.get("query") or "")
    return draft_reply(hits, payload.get("query") or "")


@router.get("/manager/dashboard")
async def manager_dashboard(user: User = Depends(current_user), session: AsyncSession = Depends(get_session)):
    require_roles(user, "manager", "admin")
    tickets = (await session.execute(
        select(TicketModel).where(TicketModel.organization_id == user.organization_id)
    )).scalars().all()
    profiles = (await session.execute(
        select(AgentProfile).where(AgentProfile.organization_id == user.organization_id)
    )).scalars().all()
    users = {
        row.id: row
        for row in (await session.execute(select(User).where(User.organization_id == user.organization_id))).scalars().all()
    }
    now = utcnow()
    workloads = []
    for profile in profiles:
        person = users.get(profile.user_id)
        if not person:
            continue
        points = await current_workload(session, user.organization_id, profile.user_id)
        workloads.append({
            "user_id": str(profile.user_id),
            "name": person.name,
            "workload_points": points,
            "capacity_points": profile.capacity_points,
            "workload_percent": round((points / profile.capacity_points) * 100, 1) if profile.capacity_points else 0,
            "on_pto": await is_on_pto(session, profile.user_id, now),
            "on_call": profile.on_call,
        })
    open_tickets = [t for t in tickets if t.status not in {"resolved", "closed"}]
    from src.desk.service import aware
    overdue = [t for t in open_tickets if t.resolution_due_at and aware(t.resolution_due_at) < now]
    reassigned = 0
    for ticket in tickets:
        acts = (await session.execute(
            select(func.count(TicketActivity.id)).where(
                TicketActivity.ticket_id == ticket.id,
                TicketActivity.action == "assigned",
            )
        )).scalar_one()
        if acts and acts > 1:
            reassigned += 1
    resolved = [t for t in tickets if t.accepted_at and t.created_at]
    accept_seconds = [
        (aware(t.accepted_at) - aware(t.created_at)).total_seconds()
        for t in tickets if t.accepted_at and t.created_at
    ]
    return {
        "open_tickets": len(open_tickets),
        "unassigned": len([t for t in open_tickets if t.assignment_state == "unassigned"]),
        "overdue": len(overdue),
        "critical": len([t for t in open_tickets if t.priority == "critical"]),
        "reassignment_count": reassigned,
        "avg_seconds_to_accept": round(sum(accept_seconds) / len(accept_seconds), 1) if accept_seconds else None,
        "workloads": workloads,
        "sla_at_risk": len([
            t for t in open_tickets
            if t.resolution_due_at and t.created_at and aware(t.resolution_due_at) > now
            and (aware(t.resolution_due_at) - now).total_seconds() < 0.2 * max((aware(t.resolution_due_at) - aware(t.created_at)).total_seconds(), 1)
        ]),
    }


@router.get("/manager/skill-coverage")
async def skill_coverage(user: User = Depends(current_user), session: AsyncSession = Depends(get_session)):
    require_roles(user, "manager", "admin")
    skills = (await session.execute(select(Skill).where(Skill.organization_id == user.organization_id))).scalars().all()
    links = (await session.execute(select(AgentSkill).where(AgentSkill.organization_id == user.organization_id))).scalars().all()
    profiles = {
        row.id: row
        for row in (await session.execute(select(AgentProfile).where(AgentProfile.organization_id == user.organization_id))).scalars().all()
    }
    users = {
        row.id: row
        for row in (await session.execute(select(User).where(User.organization_id == user.organization_id))).scalars().all()
    }
    now = utcnow()
    coverage = []
    for skill in skills:
        holders = []
        for link in links:
            if link.skill_id != skill.id or link.level != "expert":
                continue
            profile = profiles.get(link.agent_id)
            if not profile:
                continue
            person = users.get(profile.user_id)
            holders.append({
                "name": person.name if person else "Unknown",
                "on_pto": await is_on_pto(session, profile.user_id, now),
            })
        available = [h for h in holders if not h["on_pto"]]
        coverage.append({
            "skill": skill.name,
            "experts": holders,
            "available_experts": len(available),
            "risk": len(available) <= 1,
        })
    return coverage


@router.get("/manager/analytics")
async def analytics(q: str, user: User = Depends(current_user), session: AsyncSession = Depends(get_session)):
    require_roles(user, "manager", "admin")
    dashboard = await manager_dashboard(user, session)
    coverage = await skill_coverage(user, session)
    query = q.lower()
    if "overload" in query or "capacity" in query or "workload" in query:
        busy = sorted(dashboard["workloads"], key=lambda row: row["workload_percent"], reverse=True)
        answer = ", ".join(f"{row['name']} is at {row['workload_percent']}%" for row in busy[:5]) or "No agents found."
    elif "skill" in query or "who can" in query or "database" in query or "postgres" in query:
        skill = next((
            row for row in coverage
            if row["skill"].lower() in query
            or ("database" in query and row["skill"] == "PostgreSQL")
            or ("postgres" in query and row["skill"] == "PostgreSQL")
        ), None)
        if skill:
            names = ", ".join(h["name"] + (" (PTO)" if h["on_pto"] else "") for h in skill["experts"])
            answer = f"{skill['skill']} experts: {names or 'none'}."
        else:
            answer = "No matching skill coverage was found."
    elif "reassign" in query:
        answer = f"{dashboard['reassignment_count']} tickets have been assigned more than once."
    elif "sla" in query:
        answer = f"{dashboard['overdue']} open tickets are past their resolution deadline, and {dashboard['sla_at_risk']} are at risk."
    else:
        answer = (
            f"There are {dashboard['open_tickets']} open tickets, {dashboard['unassigned']} unassigned, "
            f"and {dashboard['critical']} critical."
        )
    return {"question": q, "answer": answer, "supporting": {"dashboard": dashboard, "coverage": coverage}}


@router.post("/assignment/simulate")
async def simulate(user: User = Depends(current_user), session: AsyncSession = Depends(get_session)):
    require_roles(user, "manager", "admin")
    tickets = (await session.execute(
        select(TicketModel).where(
            TicketModel.organization_id == user.organization_id,
            TicketModel.status.notin_(["resolved", "closed"]),
        )
    )).scalars().all()
    results = []
    for ticket in tickets[:25]:
        # Simulation reuses the engine without writing a new assignment.
        from src.desk.assignment import TicketNeed, evaluate
        from src.desk.service import load_candidates, policy_for
        decision = evaluate(
            TicketNeed(
                team_id=str(ticket.team_id) if ticket.team_id else None,
                priority=ticket.priority,
                required_skills=ticket.required_skills or [],
                confidential=bool(ticket.confidential),
            ),
            await load_candidates(session, ticket.organization_id, ticket.team_id, ticket.requester_id, utcnow()),
            utcnow(),
            await policy_for(session, ticket.organization_id),
        )
        results.append({
            "ticket_id": str(ticket.id),
            "number": ticket.number,
            "subject": ticket.subject,
            "current_assignee_id": str(ticket.assignee_id) if ticket.assignee_id else None,
            "simulated_assignee": decision.selected_name,
            "explanation": decision.explanation,
        })
    return {"results": results}


@router.get("/time-off")
async def list_time_off(user: User = Depends(current_user), session: AsyncSession = Depends(get_session)):
    stmt = select(TimeOff).where(TimeOff.organization_id == user.organization_id)
    if user.role not in {"admin", "manager"}:
        stmt = stmt.where(TimeOff.user_id == user.id)
    rows = (await session.execute(stmt.order_by(TimeOff.starts_at))).scalars().all()
    return [{
        "id": str(row.id),
        "user_id": str(row.user_id),
        "starts_at": row.starts_at.isoformat(),
        "ends_at": row.ends_at.isoformat(),
        "reason": row.reason,
        "status": row.status,
    } for row in rows]


@router.post("/time-off")
async def create_time_off(payload: TimeOffRequest, user: User = Depends(current_user), session: AsyncSession = Depends(get_session)):
    target = UUID(payload.user_id) if payload.user_id and user.role in {"admin", "manager"} else user.id
    row = TimeOff(
        organization_id=user.organization_id,
        user_id=target,
        starts_at=payload.starts_at,
        ends_at=payload.ends_at,
        reason=payload.reason,
        status="approved" if user.role in {"admin", "manager"} else "pending",
    )
    session.add(row)
    await session.flush()
    return {"id": str(row.id), "status": row.status}


@router.get("/time-off/{time_off_id}/handover")
async def handover(time_off_id: str, user: User = Depends(current_user), session: AsyncSession = Depends(get_session)):
    require_roles(user, "manager", "admin", "agent")
    row = await session.get(TimeOff, parse_uuid(time_off_id, "Leave not found"))
    if not row or row.organization_id != user.organization_id:
        raise HTTPException(status_code=404, detail="Leave not found")
    tickets = (await session.execute(
        select(TicketModel).where(
            TicketModel.organization_id == user.organization_id,
            TicketModel.assignee_id == row.user_id,
            TicketModel.status.notin_(["resolved", "closed"]),
        )
    )).scalars().all()
    from src.desk.assignment import TicketNeed, evaluate
    from src.desk.service import load_candidates, policy_for
    items = []
    for ticket in tickets:
        decision = evaluate(
            TicketNeed(
                team_id=str(ticket.team_id) if ticket.team_id else None,
                priority=ticket.priority,
                required_skills=ticket.required_skills or [],
                confidential=bool(ticket.confidential),
            ),
            await load_candidates(session, ticket.organization_id, ticket.team_id, ticket.requester_id, utcnow()),
            utcnow(),
            await policy_for(session, ticket.organization_id),
        )
        from src.desk.service import aware
        deadline_during_leave = bool(
            ticket.resolution_due_at
            and aware(row.starts_at) <= aware(ticket.resolution_due_at) <= aware(row.ends_at)
        )
        items.append({
            "ticket_id": str(ticket.id),
            "number": ticket.number,
            "subject": ticket.subject,
            "deadline_during_leave": deadline_during_leave,
            "recommended_owner": decision.selected_name,
            "recommended_owner_id": decision.selected_user_id,
            "explanation": decision.explanation,
        })
    summary = f"{len(items)} unresolved tickets need coverage during this leave."
    return {"summary": summary, "tickets": items}


@router.post("/time-off/{time_off_id}/handover/approve")
async def approve_handover(time_off_id: str, user: User = Depends(current_user), session: AsyncSession = Depends(get_session)):
    require_roles(user, "manager", "admin")
    plan = await handover(time_off_id, user, session)
    moved = 0
    for item in plan["tickets"]:
        if not item["recommended_owner_id"]:
            continue
        ticket = await session.get(TicketModel, UUID(item["ticket_id"]))
        await assign_ticket(session, ticket, actor_id=user.id, override_user_id=item["recommended_owner_id"], reason="PTO handover")
        moved += 1
    return {"reassigned": moved}


@router.get("/admin/users")
async def admin_users(user: User = Depends(current_user), session: AsyncSession = Depends(get_session)):
    require_roles(user, "admin", "manager")
    rows = (await session.execute(select(User).where(User.organization_id == user.organization_id))).scalars().all()
    return [user_out(row) for row in rows]


@router.post("/admin/users")
async def create_user(payload: UserCreateRequest, user: User = Depends(current_user), session: AsyncSession = Depends(get_session)):
    require_roles(user, "admin")
    if payload.role not in {"admin", "manager", "agent", "requester"}:
        raise HTTPException(status_code=400, detail="Unknown role")
    if "@" not in payload.email:
        raise HTTPException(status_code=400, detail="A valid email is required")
    existing = (await session.execute(
        select(User).where(User.organization_id == user.organization_id, User.email == payload.email.lower())
    )).scalar_one_or_none()
    if existing:
        raise HTTPException(status_code=400, detail="A user with that email already exists")
    created = User(
        organization_id=user.organization_id,
        email=payload.email.lower(),
        name=payload.name,
        role=payload.role,
        password_hash=hash_password(payload.password),
    )
    session.add(created)
    await session.flush()
    return user_out(created)


@router.get("/admin/teams")
async def admin_teams(user: User = Depends(current_user), session: AsyncSession = Depends(get_session)):
    require_roles(user, "admin", "manager", "agent")
    teams = (await session.execute(select(Team).where(Team.organization_id == user.organization_id))).scalars().all()
    profiles = (await session.execute(select(AgentProfile).where(AgentProfile.organization_id == user.organization_id))).scalars().all()
    users = {
        row.id: row
        for row in (await session.execute(select(User).where(User.organization_id == user.organization_id))).scalars().all()
    }
    skills = {row.id: row.name for row in (await session.execute(select(Skill).where(Skill.organization_id == user.organization_id))).scalars().all()}
    links = (await session.execute(select(AgentSkill).where(AgentSkill.organization_id == user.organization_id))).scalars().all()
    by_agent = {}
    for link in links:
        by_agent.setdefault(link.agent_id, []).append({"name": skills.get(link.skill_id), "level": link.level})
    members = []
    now = utcnow()
    for profile in profiles:
        person = users.get(profile.user_id)
        points = await current_workload(session, user.organization_id, profile.user_id)
        members.append({
            "user_id": str(profile.user_id),
            "name": person.name if person else "",
            "team_id": str(profile.team_id) if profile.team_id else None,
            "capacity_points": profile.capacity_points,
            "workload_percent": round((points / profile.capacity_points) * 100, 1) if profile.capacity_points else 0,
            "on_pto": await is_on_pto(session, profile.user_id, now),
            "on_call": profile.on_call,
            "skills": by_agent.get(profile.id, []),
            "working_hours": profile.working_hours,
        })
    return {
        "teams": [{"id": str(team.id), "name": team.name, "lead_user_id": str(team.lead_user_id) if team.lead_user_id else None} for team in teams],
        "agents": members,
    }


@router.post("/admin/desks")
async def create_desk(payload: DeskCreateRequest, user: User = Depends(current_user), session: AsyncSession = Depends(get_session)):
    require_roles(user, "admin")
    duplicate = (await session.execute(
        select(ServiceDesk).where(ServiceDesk.organization_id == user.organization_id, ServiceDesk.slug == payload.slug)
    )).scalar_one_or_none()
    if duplicate:
        raise HTTPException(status_code=400, detail="A desk with that slug already exists")
    desk = ServiceDesk(
        organization_id=user.organization_id,
        name=payload.name,
        slug=payload.slug,
        description=payload.description,
        template=payload.template,
    )
    session.add(desk)
    await session.flush()
    return {"id": str(desk.id)}


@router.post("/admin/request-types")
async def create_request_type(payload: RequestTypeCreateRequest, user: User = Depends(current_user), session: AsyncSession = Depends(get_session)):
    require_roles(user, "admin")
    item = RequestType(
        organization_id=user.organization_id,
        desk_id=UUID(payload.desk_id),
        name=payload.name,
        category=payload.category,
        team_id=UUID(payload.team_id) if payload.team_id else None,
        workload_points=payload.workload_points,
        required_skills=payload.required_skills,
        confidential=payload.confidential,
        requires_approval=payload.requires_approval,
        fields=payload.fields,
    )
    session.add(item)
    await session.flush()
    return {"id": str(item.id)}


@router.get("/admin/policies")
async def get_policies(user: User = Depends(current_user), session: AsyncSession = Depends(get_session)):
    require_roles(user, "admin", "manager")
    assignment = (await session.execute(
        select(AssignmentPolicy).where(AssignmentPolicy.organization_id == user.organization_id)
    )).scalar_one_or_none()
    slas = (await session.execute(select(SlaPolicy).where(SlaPolicy.organization_id == user.organization_id))).scalars().all()
    rules = (await session.execute(select(WorkflowRule).where(WorkflowRule.organization_id == user.organization_id))).scalars().all()
    org = await session.get(Organization, user.organization_id)
    return {
        "ai_mode": org.ai_mode,
        "webhook_url": org.webhook_url,
        "assignment": None if not assignment else {
            "require_mandatory_skills": assignment.require_mandatory_skills,
            "skill_weight": assignment.skill_weight,
            "capacity_weight": assignment.capacity_weight,
            "fairness_weight": assignment.fairness_weight,
            "continuity_weight": assignment.continuity_weight,
            "max_workload_percent": assignment.max_workload_percent,
        },
        "sla": [{
            "priority": row.priority,
            "response_minutes": row.response_minutes,
            "resolution_minutes": row.resolution_minutes,
            "acceptance_minutes": row.acceptance_minutes,
        } for row in slas],
        "workflows": [{
            "id": str(row.id),
            "name": row.name,
            "trigger": row.trigger,
            "conditions": row.conditions,
            "actions": row.actions,
            "enabled": row.enabled,
        } for row in rules],
    }


@router.post("/integrations/email")
async def inbound_email(
    payload: EmailInboundRequest,
    session: AsyncSession = Depends(get_session),
    _: None = Depends(require_ingest_token),
):
    """Create or update a ticket from an inbound email. Used by a mail relay."""
    if "@" not in payload.from_email:
        raise HTTPException(status_code=400, detail="A valid from_email is required")
    org = (await session.execute(
        select(Organization).where(Organization.slug == payload.organization.strip().lower())
    )).scalar_one_or_none()
    if not org:
        raise HTTPException(status_code=404, detail="Organization not found")
    if payload.in_reply_to_ticket:
        ticket = (await session.execute(
            select(TicketModel).where(
                TicketModel.organization_id == org.id,
                TicketModel.external_id == payload.in_reply_to_ticket,
            )
        )).scalar_one_or_none()
        if not ticket:
            raise HTTPException(status_code=404, detail="Ticket not found")
        session.add(TicketComment(
            organization_id=org.id,
            ticket_id=ticket.id,
            body=payload.body,
            visibility="public",
        ))
        return {"ticket_id": str(ticket.id), "threaded": True}

    user = (await session.execute(
        select(User).where(User.organization_id == org.id, User.email == payload.from_email.lower())
    )).scalar_one_or_none()
    if not user:
        user = User(
            organization_id=org.id,
            email=payload.from_email.lower(),
            name=payload.from_email.split("@")[0],
            role="requester",
            password_hash=hash_password(uuid_token()),
        )
        session.add(user)
        await session.flush()
    desk = (await session.execute(
        select(ServiceDesk).where(ServiceDesk.organization_id == org.id, ServiceDesk.slug == payload.desk_slug)
    )).scalar_one_or_none()
    if not desk:
        raise HTTPException(status_code=400, detail="Unknown service desk")
    request_type = (await session.execute(
        select(RequestType).where(RequestType.desk_id == desk.id)
    )).scalars().first()
    if not request_type:
        raise HTTPException(status_code=400, detail="No request type is configured for that desk")
    ticket = await create_ticket(session, org, user, {
        "desk_id": str(desk.id),
        "request_type_id": str(request_type.id),
        "subject": payload.subject,
        "content": payload.body,
        "custom_fields": _email_defaults(request_type),
    })
    return {"ticket_id": str(ticket.id), "number": ticket.number, "threaded": False}


def uuid_token() -> str:
    from uuid import uuid4
    return uuid4().hex


def _email_defaults(request_type: RequestType) -> dict:
    values = {}
    for field in request_type.fields or []:
        if field.get("required"):
            if field.get("type") == "select" and field.get("options"):
                values[field["key"]] = field["options"][0]
            elif field.get("type") == "date":
                values[field["key"]] = datetime.now(timezone.utc).date().isoformat()
            else:
                values[field["key"]] = "provided-by-email"
    return values


@router.get("/triage/preview")
async def triage_preview(subject: str, content: str, user: User = Depends(current_user)):
    result = keyword_triage(subject, content)
    return result.__dict__


@router.get("/internal/sla-sweep", include_in_schema=False)
@router.post("/internal/sla-sweep")
async def sla_sweep(_: None = Depends(require_cron_secret)):
    from src.infrastructure.database import get_session_context
    from src.main import sla_config_manager
    from src.sla.infrastructure.external import SlackClient
    from src.sla.services import SLAEvaluator

    async with get_session_context() as session:
        evaluator = SLAEvaluator(sla_config_manager, SlackClient())
        result = await evaluator.evaluate(session)
    return result


@router.get("/internal/assignment-sweep", include_in_schema=False)
@router.post("/internal/assignment-sweep")
async def assignment_sweep_endpoint(_: None = Depends(require_cron_secret)):
    from src.desk.service import sweep_unaccepted
    from src.infrastructure.database import get_session_context

    async with get_session_context() as session:
        moved = await sweep_unaccepted(session)
    return {"reassigned": moved}
