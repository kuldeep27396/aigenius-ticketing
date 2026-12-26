"""
Ticket triage that works without an LLM.

Keyword rules classify against the organization's own categories. An optional
LLM can refine the result when a provider is configured.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass


@dataclass
class TriageResult:
    category: str
    subcategory: str
    priority: str
    language: str
    required_skills: list
    missing_information: list
    summary: str
    confidence: float
    reasoning: str
    source: str


CATEGORY_RULES = [
    {
        "category": "Database",
        "subcategory": "Performance",
        "keywords": ["database", "postgres", "postgresql", "sql", "latency", "slow query"],
        "skills": [{"name": "PostgreSQL", "level": "expert"}, {"name": "Performance", "level": "intermediate"}],
    },
    {
        "category": "Network",
        "subcategory": "Connectivity",
        "keywords": ["vpn", "wifi", "network", "internet", "dns", "connectivity"],
        "skills": [{"name": "Networking", "level": "intermediate"}],
    },
    {
        "category": "Access",
        "subcategory": "Accounts",
        "keywords": ["password", "login", "access", "permission", "sso", "mfa"],
        "skills": [{"name": "Identity", "level": "beginner"}],
    },
    {
        "category": "Hardware",
        "subcategory": "Devices",
        "keywords": ["laptop", "macbook", "monitor", "keyboard", "device"],
        "skills": [{"name": "Hardware", "level": "beginner"}],
    },
    {
        "category": "Payroll",
        "subcategory": "Compensation",
        "keywords": ["payroll", "salary", "payslip", "tax"],
        "skills": [{"name": "Payroll", "level": "intermediate"}],
    },
    {
        "category": "Leave",
        "subcategory": "Time off",
        "keywords": ["leave", "pto", "vacation", "holiday", "absence"],
        "skills": [{"name": "HR Operations", "level": "beginner"}],
    },
    {
        "category": "Onboarding",
        "subcategory": "New hire",
        "keywords": ["onboarding", "new hire", "joining", "first day"],
        "skills": [{"name": "HR Operations", "level": "intermediate"}],
    },
    {
        "category": "Shipping",
        "subcategory": "Delays",
        "keywords": ["shipment", "delivery", "warehouse", "tracking", "freight"],
        "skills": [{"name": "Logistics", "level": "intermediate"}],
    },
    {
        "category": "Billing",
        "subcategory": "Invoices",
        "keywords": ["invoice", "billing", "payment", "refund", "charge"],
        "skills": [{"name": "Billing", "level": "intermediate"}],
    },
    {
        "category": "Product",
        "subcategory": "Enquiry",
        "keywords": ["product", "feature", "how do i", "enquiry", "inquiry"],
        "skills": [{"name": "Customer Support", "level": "beginner"}],
    },
]

PRIORITY_RULES = [
    ("critical", ["production", "outage", "unable to complete", "customers are unable", "payment failures", "down", "breach"]),
    ("high", ["urgent", "blocked", "cannot work", "asap", "major"]),
    ("low", ["question", "how do i", "when you can", "minor"]),
]


def detect_language(text: str) -> str:
    sample = text.lower()
    if re.search(r"\b(el|la|los|por favor|gracias)\b", sample):
        return "es"
    if re.search(r"\b(le|la|les|bonjour|merci)\b", sample):
        return "fr"
    return "en"


def keyword_triage(subject: str, content: str, fallback_category: str = "General") -> TriageResult:
    text = f"{subject} {content}".lower()
    best = None
    best_hits = 0
    for rule in CATEGORY_RULES:
        hits = sum(1 for kw in rule["keywords"] if kw in text)
        if hits > best_hits:
            best = rule
            best_hits = hits

    priority = "medium"
    for level, words in PRIORITY_RULES:
        if any(word in text for word in words):
            priority = level
            break

    missing = []
    if len(content.strip()) < 24:
        missing.append("description")
    if best and best["category"] == "Hardware" and "serial" not in text and "device" not in text:
        missing.append("device identifier")
    if best and best["category"] == "Billing" and not re.search(r"\b(inv|invoice)[- ]?\d+", text):
        missing.append("invoice number")

    category = best["category"] if best else fallback_category
    subcategory = best["subcategory"] if best else "General"
    skills = best["skills"] if best else []
    summary = subject.strip() or content.strip()[:140]
    confidence = 0.55 + min(best_hits, 4) * 0.1 if best else 0.35
    reasoning = (
        f"Matched {best_hits} keyword signal(s) for {category}."
        if best
        else "No category keywords matched; using the request type default."
    )
    return TriageResult(
        category=category,
        subcategory=subcategory,
        priority=priority,
        language=detect_language(text),
        required_skills=skills,
        missing_information=missing,
        summary=summary,
        confidence=round(min(confidence, 0.95), 2),
        reasoning=reasoning,
        source="rules",
    )


async def llm_triage(llm_client, subject: str, content: str, categories: list[str], fallback: TriageResult) -> TriageResult:
    """Ask the configured LLM to classify using the organization's categories."""
    if llm_client is None:
        return fallback
    prompt = {
        "role": "user",
        "content": (
            "Classify this service desk ticket. Return JSON only with keys "
            "category, subcategory, priority, required_skills, missing_information, summary, confidence, reasoning.\n"
            f"Allowed categories: {', '.join(categories) or 'any'}\n"
            "priority must be one of critical, high, medium, low.\n"
            "required_skills is a list of {name, level} where level is beginner, intermediate, or expert.\n\n"
            f"Subject: {subject}\nDescription: {content}"
        ),
    }
    try:
        response = await llm_client.chat_completion(
            messages=[
                {"role": "system", "content": "You classify internal service requests. Reply with JSON only."},
                prompt,
            ],
            temperature=0.1,
            max_tokens=500,
            operation="classification",
        )
        text = response.content
        if "```" in text:
            text = text.split("```")[1]
            text = text.replace("json", "", 1).strip()
        data = json.loads(text)
        category = data.get("category") or fallback.category
        if categories and category not in categories:
            category = fallback.category
        priority = data.get("priority") if data.get("priority") in {"critical", "high", "medium", "low"} else fallback.priority
        return TriageResult(
            category=category,
            subcategory=data.get("subcategory") or fallback.subcategory,
            priority=priority,
            language=fallback.language,
            required_skills=data.get("required_skills") or fallback.required_skills,
            missing_information=data.get("missing_information") or fallback.missing_information,
            summary=data.get("summary") or fallback.summary,
            confidence=float(data.get("confidence") or fallback.confidence),
            reasoning=data.get("reasoning") or fallback.reasoning,
            source="llm",
        )
    except Exception:
        return fallback


def similarity(a: str, b: str) -> float:
    left = set(re.findall(r"[a-z0-9]+", a.lower()))
    right = set(re.findall(r"[a-z0-9]+", b.lower()))
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)
