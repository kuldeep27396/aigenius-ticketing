"""
Configuration Module
====================

Application settings and configuration management using Pydantic.
"""

import os
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field, field_validator, model_validator
from functools import lru_cache
from pathlib import Path
from typing import List, Optional

INSECURE_JWT_DEFAULT = "dev-only-change-me"


class Settings(BaseSettings):
    """
    Application settings loaded from environment variables.

    Uses Pydantic for validation and type safety.
    """

    # ========== Application ==========
    app_name: str = Field(default="ticket-service", description="Application name")
    app_version: str = Field(default="1.0.0", description="Application version")
    environment: str = Field(default="development", description="Environment name")
    debug: bool = Field(default=False, description="Enable debug mode")

    # ========== Server ==========
    host: str = Field(default="0.0.0.0", description="Server host")
    port: int = Field(default=8000, description="Server port", ge=1, le=65535)

    # ========== Database ==========
    database_url: str = Field(
        default="sqlite+aiosqlite:///./data/aigenius.db",
        description="Database URL. SQLite by default for self-hosted installs; PostgreSQL is also supported."
    )
    db_pool_size: int = Field(default=5, description="Database connection pool size", ge=1)
    db_max_overflow: int = Field(default=10, description="Max overflow connections", ge=0)

    # ========== SLA Configuration ==========
    sla_config_path: Path = Field(
        default=Path("sla_config.yaml"),
        description="Path to SLA configuration YAML file"
    )
    sla_evaluation_interval: int = Field(
        default=60,
        description="Seconds between SLA evaluations",
        ge=10
    )

    # ========== Slack Integration ==========
    slack_webhook_url: Optional[str] = Field(
        default=None,
        description="Slack webhook URL for notifications"
    )
    slack_channel: str = Field(
        default="#all-customer-tickets",
        description="Slack channel for SLA notifications"
    )
    slack_timeout_seconds: float = Field(
        default=5.0,
        description="Timeout for Slack API calls",
        ge=0.1,
        le=30
    )

    # ========== LLM Configuration ==========
    groq_api_key: Optional[str] = Field(
        default=None,
        description="Groq API key (OpenAI-compatible, fast & free)"
    )
    openai_api_key: Optional[str] = Field(
        default=None,
        description="OpenAI API key"
    )
    zai_api_key: Optional[str] = Field(
        default=None,
        description="Z.AI API key for GLM 4.7 (deprecated, use Groq)"
    )
    mock_llm: bool = Field(
        default=False,
        description="Use mock LLM responses for testing (no API calls)"
    )

    # ========== Zilliz Cloud (Managed Milvus) Configuration ==========
    zilliz_uri: str = Field(
        default="",
        description="Zilliz Cloud cluster URI (get from console, e.g., https://inxxx.aws-us-west-2.vectordb-uat3.zillizcloud.com)"
    )
    zilliz_api_key: str = Field(
        default="",
        description="Zilliz Cloud API key"
    )
    zilliz_cluster_id: str = Field(
        default="",
        description="Zilliz Cloud cluster ID (deprecated - use zilliz_uri instead)"
    )
    milvus_collection_name: str = Field(
        default="tickets_docs",
        description="Milvus collection name"
    )
    embedding_dimension: int = Field(
        default=1024,
        description="Embedding vector dimension",
        ge=128
    )
    top_k_results: int = Field(
        default=5,
        description="Number of documents to retrieve in RAG",
        ge=1,
        le=20
    )
    chunk_size: int = Field(
        default=1000,
        description="Character size for document chunks",
        ge=100
    )
    chunk_overlap: int = Field(
        default=200,
        description="Overlap between document chunks",
        ge=0
    )

    # ========== LLM Settings ==========
    llm_model: str = Field(
        default="openrouter/free",
        description="Default LLM. OpenRouter free router is used when OPENROUTER_API_KEY is set."
    )
    embedding_model: str = Field(
        default="embedding-2",
        description="Z.AI embedding model"
    )
    llm_temperature: float = Field(
        default=0.3,
        description="Default temperature for LLM",
        ge=0.0,
        le=1.0
    )
    llm_max_tokens: int = Field(
        default=1000,
        description="Default max tokens for LLM generation",
        ge=1,
        le=32768  # Groq Llama 3.3 supports up to 128k
    )

    # ========== CORS ==========
    cors_origins: List[str] = Field(
        default=[
            "http://localhost:3000",
            "http://localhost:8080",
            "http://localhost:8000",
            "http://localhost:5173",
        ],
        description="Allowed CORS origins"
    )

    # ========== Service desk ==========
    jwt_secret: str = Field(
        default=INSECURE_JWT_DEFAULT,
        description="HMAC secret for session tokens. Required in production."
    )
    jwt_expire_minutes: int = Field(default=60 * 12, description="Session lifetime in minutes", ge=5)
    upload_dir: Path = Field(default=Path("data/uploads"), description="Attachment storage directory")
    seed_demo: bool = Field(default=True, description="Seed the Acme demo organization on startup")
    assignment_sweep_seconds: int = Field(default=30, description="Seconds between assignment acceptance sweeps", ge=5)
    api_key: Optional[str] = Field(default=None, description="Shared key for SLA and triage ingest APIs")
    email_ingest_token: Optional[str] = Field(
        default="dev-ingest-token",
        description="Required X-Ingest-Token for inbound email ticket creation"
    )
    cron_secret: Optional[str] = Field(
        default="dev-cron-secret",
        description="Required X-Cron-Secret for HTTP sweep endpoints"
    )
    login_max_attempts: int = Field(default=5, description="Sign-in attempts per email and IP per minute", ge=1)

    # ========== OpenRouter ==========
    openrouter_api_key: Optional[str] = Field(
        default=None,
        description="OpenRouter API key. Free models are used by default."
    )

    # ========== Rate Limiting ==========
    rate_limit_per_minute: int = Field(
        default=100,
        description="Max requests per minute per IP",
        ge=1
    )

    # ========== Grafana OTLP Metrics ==========
    grafana_host: Optional[str] = Field(
        default=None,
        description="Grafana OTLP gateway URL (e.g., https://otlp-gateway-prod-ap-south-1.grafana.net)"
    )
    grafana_api_key: Optional[str] = Field(
        default=None,
        description="Grafana API key for OTLP authentication"
    )
    grafana_instance_id: Optional[str] = Field(
        default=None,
        description="Grafana instance ID for OTLP authentication"
    )

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore"
    )

    @field_validator("environment")
    @classmethod
    def validate_environment(cls, v: str) -> str:
        """Ensure environment is one of allowed values."""
        allowed = {"development", "staging", "production"}
        if v not in allowed:
            raise ValueError(f"environment must be one of {allowed}")
        return v

    @field_validator("cors_origins", mode="before")
    @classmethod
    def split_cors(cls, value):
        if isinstance(value, str):
            return [item.strip() for item in value.split(",") if item.strip()]
        return value

    @model_validator(mode="after")
    def enforce_production_secrets(self):
        origins = list(self.cors_origins)
        vercel_url = os.getenv("VERCEL_URL")
        if vercel_url:
            origin = f"https://{vercel_url.rstrip('/')}"
            if origin not in origins:
                origins.append(origin)
        vercel_env = os.getenv("VERCEL_PROJECT_PRODUCTION_URL")
        if vercel_env:
            origin = vercel_env if vercel_env.startswith("http") else f"https://{vercel_env}"
            if origin not in origins:
                origins.append(origin)
        object.__setattr__(self, "cors_origins", origins)
        if self.environment in {"production", "staging"}:
            if not self.jwt_secret or self.jwt_secret == INSECURE_JWT_DEFAULT:
                raise ValueError("JWT_SECRET must be set to a unique value in production")
            if len(self.jwt_secret) < 32:
                raise ValueError("JWT_SECRET must be at least 32 characters in production")
            if self.email_ingest_token in {None, "", "dev-ingest-token"}:
                object.__setattr__(self, "email_ingest_token", None)
            if self.cron_secret in {None, "", "dev-cron-secret"}:
                object.__setattr__(self, "cron_secret", None)
            seed_flag = os.getenv("SEED_DEMO", "").strip().lower() in {"1", "true", "yes"}
            object.__setattr__(self, "seed_demo", seed_flag)
        if os.getenv("VERCEL"):
            object.__setattr__(self, "upload_dir", Path("/tmp/uploads"))
        return self


@lru_cache()
def get_settings() -> Settings:
    """Returns cached Settings instance."""
    return Settings()


# Global settings instance
settings = get_settings()


# ========== Constants ==========

class ProductCategory(str):
    """Product categories for ticket classification."""
    CASB = "CASB"           # Cloud Access Security Broker
    SWG = "SWG"             # Secure Web Gateway
    ZTNA = "ZTNA"           # Zero Trust Network Access
    DLP = "DLP"             # Data Loss Prevention
    SSPM = "SSPM"           # SaaS Security Posture Management
    CFW = "CFW"             # Cloud Firewall
    GENERAL = "GENERAL"     # General/Other


class UrgencyLevel(str):
    """Ticket urgency levels."""
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class Priority(str):
    """Ticket priority levels."""
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class CustomerTier(str):
    """Customer tier levels."""
    ENTERPRISE = "enterprise"
    BUSINESS = "business"
    STANDARD = "standard"
    FREE = "free"


class TicketStatus(str):
    """Ticket lifecycle statuses."""
    OPEN = "open"
    CREATED = "created"
    TRIAGED = "triaged"
    ASSIGNED = "assigned"
    ACCEPTED = "accepted"
    IN_PROGRESS = "in_progress"
    PENDING_CUSTOMER = "pending_customer"
    PENDING_APPROVAL = "pending_approval"
    PENDING_VENDOR = "pending_vendor"
    RESOLVED = "resolved"
    CLOSED = "closed"
    REOPENED = "reopened"


class SLAType(str):
    """Types of SLA clocks."""
    RESPONSE = "response"
    RESOLUTION = "resolution"


class AlertType(str):
    """SLA alert types."""
    WARNING = "warning"
    BREACH = "breach"


class SLAState(str):
    """SLA status states."""
    ON_TRACK = "on_track"
    AT_RISK = "at_risk"
    BREACHED = "breached"
    MET = "met"


# ========== Lists for validation ==========

PRODUCT_CATEGORIES = [
    ProductCategory.CASB, ProductCategory.SWG, ProductCategory.ZTNA,
    ProductCategory.DLP, ProductCategory.SSPM, ProductCategory.CFW,
    ProductCategory.GENERAL
]
URGENCY_LEVELS = [
    UrgencyLevel.CRITICAL, UrgencyLevel.HIGH,
    UrgencyLevel.MEDIUM, UrgencyLevel.LOW
]
VALID_PRIORITIES = [
    Priority.CRITICAL, Priority.HIGH,
    Priority.MEDIUM, Priority.LOW
]
VALID_CUSTOMER_TIERS = [
    CustomerTier.ENTERPRISE, CustomerTier.BUSINESS,
    CustomerTier.STANDARD, CustomerTier.FREE
]
VALID_STATUSES = [
    TicketStatus.OPEN, TicketStatus.CREATED, TicketStatus.TRIAGED,
    TicketStatus.ASSIGNED, TicketStatus.ACCEPTED, TicketStatus.IN_PROGRESS,
    TicketStatus.PENDING_CUSTOMER, TicketStatus.PENDING_APPROVAL,
    TicketStatus.PENDING_VENDOR, TicketStatus.RESOLVED, TicketStatus.CLOSED,
    TicketStatus.REOPENED
]

OPEN_TICKET_STATUSES = [
    TicketStatus.OPEN, TicketStatus.CREATED, TicketStatus.TRIAGED,
    TicketStatus.ASSIGNED, TicketStatus.ACCEPTED, TicketStatus.IN_PROGRESS,
    TicketStatus.PENDING_CUSTOMER, TicketStatus.PENDING_APPROVAL,
    TicketStatus.PENDING_VENDOR, TicketStatus.REOPENED
]
VALID_SLA_TYPES = [SLAType.RESPONSE, SLAType.RESOLUTION]
VALID_ALERT_TYPES = [AlertType.WARNING, AlertType.BREACH]
VALID_SLA_STATES = [SLAState.ON_TRACK, SLAState.AT_RISK, SLAState.BREACHED, SLAState.MET]
