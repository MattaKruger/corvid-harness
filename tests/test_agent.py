"""Provider selection in :mod:`corvid_harness.agent`.

``azure`` and ``azure-deepseek`` share one endpoint, key, and API version and differ only
in the deployment name, so the risk worth pinning is the dispatch sending both to the same
deployment. Constructing ``OpenAIChatModel`` does no network work.
"""

from __future__ import annotations

from corvid_harness.agent import build_model
from corvid_harness.config import settings


def test_azure_providers_resolve_to_their_own_deployment(monkeypatch):
    monkeypatch.setattr(settings, "azure_openai_base_url", "https://example.openai.azure.com")
    monkeypatch.setattr(settings, "azure_openai_api_key", "azure-key")
    monkeypatch.setattr(settings, "azure_openai_api_version", "2024-10-21-preview")
    monkeypatch.setattr(settings, "azure_openai_deployment", "gpt-5.1")
    monkeypatch.setattr(settings, "azure_deepseek_deployment", "DeepSeek-V4-Flash")

    assert build_model("azure").model_name == "gpt-5.1"
    assert build_model("azure-deepseek").model_name == "DeepSeek-V4-Flash"
