"""Ollama LLM provider — used in development."""
import logging
import httpx
from typing import Optional
from recruitment_ai.services.llm.base import BaseLLMProvider, LLMGenerationResult
from recruitment_ai.config.settings import settings

logger = logging.getLogger(__name__)


class OllamaProvider(BaseLLMProvider):

    def __init__(self):
        self.base_url = settings.OLLAMA_BASE_URL.rstrip("/")
        self.timeout = settings.OLLAMA_TIMEOUT
        self._client: Optional[httpx.AsyncClient] = None

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self.timeout)
        return self._client

    def _get_model(self, brain_name: str) -> str:
        models = settings.OLLAMA_MODELS
        if isinstance(models, dict):
            return models.get(brain_name.lower(), settings.OLLAMA_DEFAULT_MODEL)
        return settings.OLLAMA_DEFAULT_MODEL

    async def generate(
        self,
        brain_name: str,
        prompt: str,
        system: Optional[str] = None,
        temperature: float = 0.3,
        max_tokens: int = 2048,
    ) -> str:
        result = await self.generate_with_metadata(
            brain_name=brain_name,
            prompt=prompt,
            system=system,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return result.text

    async def generate_with_metadata(
        self,
        brain_name: str,
        prompt: str,
        system: Optional[str] = None,
        temperature: float = 0.3,
        max_tokens: int = 2048,
    ) -> LLMGenerationResult:
        model = self._get_model(brain_name)
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        last_exc = None
        for attempt in range(3):
            try:
                client = await self._get_client()
                logger.info(
                    "Calling Ollama | url=%s | model=%s | brain=%s | num_predict=%d",
                    self.base_url,
                    model,
                    brain_name,
                    max_tokens,
                )
                resp = await client.post(
                    f"{self.base_url}/api/chat",
                    json={
                        "model": model,
                        "messages": messages,
                        "stream": False,
                        "options": {"temperature": temperature, "num_predict": max_tokens, "top_p": 0.9},
                    },
                )
                resp.raise_for_status()
                data = resp.json()
                text = data.get("message", {}).get("content", "")
                done = data.get("done", True)
                done_reason = data.get("done_reason") or ("stop" if done else "incomplete")
                truncated = (not done) or (done_reason == "length")
                if truncated:
                    logger.warning(
                        "Ollama output truncated (done=%s, done_reason=%s) | model=%s | brain=%s | num_predict=%d",
                        done,
                        done_reason,
                        model,
                        brain_name,
                        max_tokens,
                    )
                usage = {
                    k: data[k]
                    for k in ("prompt_eval_count", "eval_count")
                    if k in data
                }
                return LLMGenerationResult(
                    text=text,
                    finish_reason=done_reason,
                    truncated=truncated,
                    provider="ollama",
                    model=model,
                    usage=usage,
                )
            except httpx.HTTPStatusError as e:
                detail = ""
                try:
                    detail = e.response.text[:300]
                except Exception:
                    pass
                logger.error(
                    "Ollama HTTP error | status=%s | url=%s | model=%s | brain=%s | detail=%s",
                    e.response.status_code,
                    self.base_url,
                    model,
                    brain_name,
                    detail,
                )
                raise RuntimeError(
                    f"Ollama HTTP {e.response.status_code} for model '{model}' at {self.base_url}: {detail or str(e)}"
                ) from e
            except (httpx.TimeoutException, httpx.ConnectError) as e:
                last_exc = e
                logger.warning(
                    "Ollama request failed (attempt %d/3) | url=%s | model=%s | brain=%s | error=%s",
                    attempt + 1,
                    self.base_url,
                    model,
                    brain_name,
                    repr(e),
                )
                import asyncio
                await asyncio.sleep(2 ** attempt)
        logger.error(
            "Ollama generate failed after 3 attempts | url=%s | model=%s | brain=%s | error=%s",
            self.base_url,
            model,
            brain_name,
            repr(last_exc),
        )
        raise last_exc or Exception("Ollama generate failed after 3 retries")

    async def embed(self, text: str) -> list[float]:
        client = await self._get_client()
        resp = await client.post(
            f"{self.base_url}/api/embeddings",
            json={"model": "nomic-embed-text", "prompt": text},
        )
        resp.raise_for_status()
        embedding = resp.json().get("embedding", [])
        return embedding if embedding else [0.0] * 768

    async def health_check(self) -> bool:
        try:
            client = await self._get_client()
            resp = await client.get(f"{self.base_url}/api/tags", timeout=5)
            return resp.status_code == 200
        except Exception:
            return False

    async def close(self):
        if self._client:
            await self._client.aclose()
            self._client = None
