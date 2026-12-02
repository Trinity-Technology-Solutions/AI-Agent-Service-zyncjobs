import logging
from typing import Optional
from recruitment_ai.services.llm.base import BaseLLMProvider, LLMGenerationResult
from recruitment_ai.config.settings import settings

logger = logging.getLogger(__name__)


class BedrockProvider(BaseLLMProvider):

    def __init__(self):
        import boto3
        self._client = boto3.client("bedrock-runtime", region_name=settings.AWS_REGION)
        self._embed_client = boto3.client("bedrock-runtime", region_name=settings.AWS_REGION)
        self.model_id = settings.BEDROCK_MODEL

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
        import asyncio
        import functools
        fn = functools.partial(
            self._sync_generate_with_metadata,
            brain_name,
            prompt,
            system,
            temperature,
            max_tokens,
        )
        return await asyncio.get_running_loop().run_in_executor(None, fn)

    def _sync_generate(
        self,
        brain_name: str,
        prompt: str,
        system: Optional[str],
        temperature: float,
        max_tokens: int,
    ) -> str:
        return self._sync_generate_with_metadata(
            brain_name, prompt, system, temperature, max_tokens
        ).text

    def _sync_generate_with_metadata(
        self,
        brain_name: str,
        prompt: str,
        system: Optional[str],
        temperature: float,
        max_tokens: int,
    ) -> LLMGenerationResult:
        logger.info(
            "Calling Bedrock | model=%s | brain=%s | max_tokens=%d",
            self.model_id,
            brain_name,
            max_tokens,
        )
        messages = [{"role": "user", "content": [{"text": prompt}]}]
        kwargs = {
            "modelId": self.model_id,
            "messages": messages,
            "inferenceConfig": {
                "maxTokens": max_tokens,
                "temperature": temperature,
            },
        }
        if system:
            kwargs["system"] = [{"text": system}]

        resp = self._client.converse(**kwargs)
        stop_reason = resp.get("stopReason") or "end_turn"
        content_blocks = resp.get("output", {}).get("message", {}).get("content", [])
        text = "".join(block.get("text", "") for block in content_blocks if isinstance(block, dict))
        usage = resp.get("usage", {})
        truncated = stop_reason in ("max_tokens", "model_context_window_exceeded")
        if truncated:
            logger.warning(
                "Bedrock output truncated (stopReason=max_tokens) | model=%s | brain=%s | max_tokens=%d",
                self.model_id,
                brain_name,
                max_tokens,
            )
        elif stop_reason not in ("end_turn", "stop_sequence"):
            logger.warning(
                "Bedrock stopped with unexpected reason=%s | model=%s | brain=%s",
                stop_reason,
                self.model_id,
                brain_name,
            )
        return LLMGenerationResult(
            text=text,
            finish_reason=stop_reason,
            truncated=truncated,
            provider="bedrock",
            model=self.model_id,
            usage=usage if isinstance(usage, dict) else {},
        )

    async def embed(self, text: str) -> list[float]:
        import asyncio
        return await asyncio.get_event_loop().run_in_executor(
            None, self._sync_embed, text
        )

    def _sync_embed(self, text: str) -> list[float]:
        import json
        body = json.dumps({"inputText": text})
        resp = self._embed_client.invoke_model(
            modelId=settings.BEDROCK_EMBED_MODEL,
            body=body,
            contentType="application/json",
            accept="application/json",
        )
        result = json.loads(resp["body"].read())
        return result.get("embedding", [])

    async def health_check(self) -> bool:
        try:
            import boto3
            client = boto3.client("bedrock", region_name=settings.AWS_REGION)
            client.list_foundation_models(byOutputModality="TEXT")
            return True
        except Exception:
            return False

    async def close(self):
        pass
