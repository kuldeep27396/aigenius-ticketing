from src.infrastructure.database import _normalize_url


def test_neon_url_uses_asyncpg_and_ssl():
    url = _normalize_url("postgresql://user:pass@ep-test.neon.tech/neondb")
    assert url.startswith("postgresql+asyncpg://")
    assert "ssl=require" in url


def test_postgres_scheme_is_upgraded():
    url = _normalize_url("postgres://user:pass@localhost:5432/app")
    assert url.startswith("postgresql+asyncpg://")
