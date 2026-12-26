import pytest
from httpx import ASGITransport, AsyncClient


@pytest.fixture
async def client(tmp_path, monkeypatch):
    db_path = tmp_path / "test.db"
    upload_dir = tmp_path / "uploads"

    from src.config import settings
    settings.database_url = f"sqlite+aiosqlite:///{db_path}"
    settings.seed_demo = True
    settings.jwt_secret = "test-secret"
    settings.mock_llm = True
    settings.upload_dir = upload_dir
    settings.sla_evaluation_interval = 60
    settings.assignment_sweep_seconds = 30
    settings.email_ingest_token = "dev-ingest-token"
    settings.cron_secret = "dev-cron-secret"
    settings.login_max_attempts = 100
    settings.environment = "development"
    settings.api_key = None
    from src.shared.api.security import reset_rate_limits
    reset_rate_limits()

    import src.infrastructure.database as database
    if database._engine is not None:
        await database.close_database()

    from src.main import app
    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as async_client:
            yield async_client

    if database._engine is not None:
        await database.close_database()
