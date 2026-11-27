"""Abstract LLM provider interface."""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class LLMGenerationResult:
    """Structured LLM generation output including completion/truncation metadata."""

    text: str
    finish_reason: str = "stop"
    truncated: bool = False
    provider: str = ""
    model: str = ""
    usage: dict = field(default_factory=dict)


class BaseLLMProvider(ABC):

    @abstractmethod
    async def generate(
        self,
        brain_name: str,
        prompt: str,
        system: Optional[str] = None,
        temperature: float = 0.3,
        max_tokens: int = 2048,
    ) -> str:
        pass

    async def generate_with_metadata(
        self,
        brain_name: str,
        prompt: str,
        system: Optional[str] = None,
        temperature: float = 0.3,
        max_tokens: int = 2048,
    ) -> LLMGenerationResult:
        text = await self.generate(
            brain_name=brain_name,
            prompt=prompt,
            system=system,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return LLMGenerationResult(text=text)

    @abstractmethod
    async def embed(self, text: str) -> list[float]:
        pass

    @abstractmethod
    async def health_check(self) -> bool:
        pass

    async def close(self):
        pass
