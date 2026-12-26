from src.core import ConfigurationException
from src.infrastructure.llm import OpenRouterLLMClient
from src.triage.infrastructure.external import LLMClientAdapter


def test_openrouter_requires_api_key(monkeypatch):
    from src.config import settings
    monkeypatch.setattr(settings, "openrouter_api_key", None)
    try:
        OpenRouterLLMClient(api_key=None)
        assert False, "expected ConfigurationException"
    except ConfigurationException:
        pass


def test_adapter_prefers_openrouter(monkeypatch):
    from src.config import settings
    monkeypatch.setattr(settings, "openrouter_api_key", "sk-or-test")
    monkeypatch.setattr(settings, "groq_api_key", "gsk-test")
    adapter = LLMClientAdapter()
    assert adapter._client.__class__.__name__ == "OpenRouterLLMClient"
