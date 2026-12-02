"""LLM Router — single entry point for all AI calls.
Matches roadmap spec:
  response = router.generate(provider="bedrock", model="claude", prompt=prompt)
"""
from typing import Optional
from recruitment_ai.services.llm.base import LLMGenerationResult


class LLMRouter:

    async def generate(
        self,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        prompt: str = "",
        brain_name: Optional[str] = None,
        system: Optional[str] = None,
        temperature: float = 0.3,
        max_tokens: int = 2048,
    ) -> str:
        result = await self.generate_with_metadata(
            provider=provider,
            model=model,
            prompt=prompt,
            brain_name=brain_name,
            system=system,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return result.text

    async def generate_with_metadata(
        self,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        prompt: str = "",
        brain_name: Optional[str] = None,
        system: Optional[str] = None,
        temperature: float = 0.3,
        max_tokens: int = 2048,
    ) -> LLMGenerationResult:
        if provider:
            text = await self._generate_with_provider(provider, model or brain_name or "default", prompt, system, temperature, max_tokens)
            return LLMGenerationResult(text=text, provider=provider, model=model or brain_name or "default")
        from recruitment_ai.services.llm.factory import get_llm
        return await get_llm().generate_with_metadata(brain_name or "chatbot", prompt, system, temperature, max_tokens)

    async def _generate_with_provider(self, provider: str, model: str, prompt: str, system: Optional[str], temperature: float, max_tokens: int) -> str:
        normalized = (provider or "").strip().lower()
        if normalized == "bedrock":
            from recruitment_ai.llm.bedrock import BedrockProvider
            llm = BedrockProvider()
        elif normalized == "ollama":
            from recruitment_ai.llm.ollama import OllamaProvider
            llm = OllamaProvider()
        else:
            raise ValueError(f"Unsupported LLM provider '{provider}'. Expected 'ollama' or 'bedrock'.")
        return await llm.generate(model, prompt, system, temperature, max_tokens)

    async def embed(self, text: str) -> list[float]:
        from recruitment_ai.services.llm.factory import get_llm
        return await get_llm().embed(text)

    async def health_check(self) -> bool:
        from recruitment_ai.services.llm.factory import get_llm
        return await get_llm().health_check()

    async def close(self):
        from recruitment_ai.services.llm.factory import get_llm
        await get_llm().close()


class LLMService:
    """Backward-compat delegate — matches original shared.llm_service.LLMService interface."""

    async def generate(self, brain_name: str, prompt: str, system: Optional[str] = None, temperature: float = 0.3, max_tokens: int = 2048) -> str:
        from recruitment_ai.llm import llm_router
        return await llm_router.generate(brain_name=brain_name, prompt=prompt, system=system, temperature=temperature, max_tokens=max_tokens)

    async def generate_with_metadata(self, brain_name: str, prompt: str, system: Optional[str] = None, temperature: float = 0.3, max_tokens: int = 2048) -> LLMGenerationResult:
        # Preserve compatibility with tests that patch LLMService.generate directly
        if self.generate.__func__ is not LLMService.generate if hasattr(self.generate, "__func__") else True:
            text = await self.generate(brain_name=brain_name, prompt=prompt, system=system, temperature=temperature, max_tokens=max_tokens)
            return LLMGenerationResult(text=text)
        from recruitment_ai.llm import llm_router
        return await llm_router.generate_with_metadata(brain_name=brain_name, prompt=prompt, system=system, temperature=temperature, max_tokens=max_tokens)

    async def embed(self, text: str) -> list[float]:
        from recruitment_ai.llm import llm_router
        return await llm_router.embed(text)

    async def health_check(self) -> bool:
        from recruitment_ai.llm import llm_router
        return await llm_router.health_check()

    async def close(self):
        from recruitment_ai.llm import llm_router
        await llm_router.close()
