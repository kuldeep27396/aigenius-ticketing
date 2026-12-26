"""JSON serializers for API responses."""

from datetime import datetime


def iso(value):
    if isinstance(value, datetime):
        return value.isoformat()
    return value


def user_out(user) -> dict:
    return {
        "id": str(user.id),
        "organization_id": str(user.organization_id),
        "email": user.email,
        "name": user.name,
        "role": user.role,
        "active": user.active,
    }


def ticket_out(ticket, extras: dict | None = None) -> dict:
    data = {
        "id": str(ticket.id),
        "external_id": ticket.external_id,
        "number": ticket.number,
        "organization_id": str(ticket.organization_id) if ticket.organization_id else None,
        "desk_id": str(ticket.desk_id) if ticket.desk_id else None,
        "request_type_id": str(ticket.request_type_id) if ticket.request_type_id else None,
        "requester_id": str(ticket.requester_id) if ticket.requester_id else None,
        "assignee_id": str(ticket.assignee_id) if ticket.assignee_id else None,
        "team_id": str(ticket.team_id) if ticket.team_id else None,
        "subject": ticket.subject,
        "content": ticket.content,
        "priority": ticket.priority,
        "status": ticket.status,
        "category": ticket.category,
        "subcategory": ticket.subcategory,
        "custom_fields": ticket.custom_fields or {},
        "workload_points": ticket.workload_points,
        "assignment_state": ticket.assignment_state,
        "assignment_explanation": ticket.assignment_explanation,
        "accepted_at": iso(ticket.accepted_at),
        "acceptance_deadline": iso(ticket.acceptance_deadline),
        "response_due_at": iso(ticket.response_due_at),
        "resolution_due_at": iso(ticket.resolution_due_at),
        "language": ticket.language,
        "duplicate_of_id": str(ticket.duplicate_of_id) if ticket.duplicate_of_id else None,
        "satisfaction_score": ticket.satisfaction_score,
        "resolution_summary": ticket.resolution_summary,
        "ai_recommendation": ticket.ai_recommendation,
        "required_skills": ticket.required_skills or [],
        "confidential": ticket.confidential,
        "created_at": iso(ticket.created_at),
        "updated_at": iso(ticket.updated_at),
        "first_response_at": iso(ticket.first_response_at),
        "resolved_at": iso(ticket.resolved_at),
    }
    if extras:
        data.update(extras)
    return data
