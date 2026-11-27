"""LLM factory — returns the correct provider based on LLM_PROVIDER env var.

Development  → LLM_PROVIDER=ollama  → OllamaProvider (local Ollama)
QA           → LLM_PROVIDER=bedrock → BedrockProvider (Claude Haiku on Bedrock)
Production   → LLM_PROVIDER=bedrock → BedrockProvider (Claude Sonnet on Bedrock)
"""
from recruitment_ai.services.llm.base import BaseLLMProvider
from recruitment_ai.config.settings import settings


def get_llm() -> BaseLLMProvider:
    provider = (settings.LLM_PROVIDER or "").strip().lower()
    if provider == "bedrock":
        from recruitment_ai.services.llm.bedrock_provider import BedrockProvider
        return BedrockProvider()
    if provider == "ollama":
        from recruitment_ai.services.llm.ollama_provider import OllamaProvider
        return OllamaProvider()
    raise ValueError(
        f"Invalid LLM_PROVIDER '{settings.LLM_PROVIDER}'. Expected 'ollama' or 'bedrock'."
    )
