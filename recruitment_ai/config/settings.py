import os
import json
from pathlib import Path
from functools import lru_cache
from pydantic_settings import BaseSettings
from pydantic import Field, validator, field_validator
from typing import Optional, Union


_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_ENV_FILE = _PROJECT_ROOT / ".env"


class Settings(BaseSettings):
    APP_NAME: str = "ZyncJobs AI"
    APP_VERSION: str = "1.0.0"
    ENVIRONMENT: str = "development"
    DEBUG: bool = False

    @validator('DEBUG', pre=True)
    def parse_debug(cls, v):
        if isinstance(v, bool):
            return v
        return str(v).lower() in ('1', 'true', 'yes', 'on')

    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8001

    # LLM Provider: "ollama" (dev) or "bedrock" (production)
    LLM_PROVIDER: str = "ollama"

    @field_validator("LLM_PROVIDER", mode="before")
    @classmethod
    def validate_llm_provider(cls, v):
        normalized = str(v or "").strip().lower()
        if normalized not in ("ollama", "bedrock"):
            raise ValueError(
                f"Invalid LLM_PROVIDER {v!r}. Expected 'ollama' or 'bedrock'."
            )
        return normalized

    # Output token limits for conversational brains (configurable via env / .env)
    CAREER_ADVICE_MAX_TOKENS: int = 2048
    CHAT_MAX_TOKENS: int = 2048

    # Ollama (development)
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_TIMEOUT: int = 120

    # Amazon Bedrock (production)
    AWS_REGION: str = "ap-south-1"
    BEDROCK_MODEL: str = "anthropic.claude-3-5-sonnet-20241022-v2:0"
    BEDROCK_EMBED_MODEL: str = "amazon.titan-embed-text-v2:0"

    # Ollama model selection (resolved from OS env / .env, with documented default)
    OLLAMA_DEFAULT_MODEL: str = "qwen2.5:3b"
    MODEL_CAREER_ADVICE: Optional[str] = None
    MODEL_SKILL_ASSESSMENT: Optional[str] = None
    MODEL_INTERVIEW_PREP: Optional[str] = None
    MODEL_RESUME_BUILDER: Optional[str] = None
    MODEL_RESUME_PARSER: Optional[str] = None
    MODEL_ATS_SCANNER: Optional[str] = None
    MODEL_JOB_MATCHING: Optional[str] = None
    MODEL_JOB_PARSER: Optional[str] = None
    MODEL_JD_GENERATOR: Optional[str] = None
    MODEL_RECRUITER: Optional[str] = None
    MODEL_CHATBOT: Optional[str] = None
    MODEL_MISTRAL: Optional[str] = None
    MODEL_GEMMA: Optional[str] = None
    MODEL_RESUME_EDIT: Optional[str] = None
    MODEL_COVER_LETTER: Optional[str] = None

    OLLAMA_MODELS: Union[dict, str] = Field(default_factory=dict)

    @property
    def _DEFAULT_MODEL(self) -> str:
        return self.OLLAMA_DEFAULT_MODEL

    @field_validator("OLLAMA_MODELS", mode="before")
    @classmethod
    def parse_ollama_models(cls, v):
        if isinstance(v, dict):
            return v
        if isinstance(v, str) and v.strip().startswith("{"):
            try:
                parsed = json.loads(v)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                pass
        # Ollama sets OLLAMA_MODELS to a directory path on Windows (e.g. D:\Ollama\models);
        # ignore non-JSON path values so model_post_init builds the brain-to-model map.
        return {}

    def model_post_init(self, __context) -> None:
        default_model = self.OLLAMA_DEFAULT_MODEL
        resolved = {
            # Candidate brains
            "career_advice": self.MODEL_CAREER_ADVICE or default_model,
            "skill_assessment": self.MODEL_SKILL_ASSESSMENT or default_model,
            "interview_prep": self.MODEL_INTERVIEW_PREP or default_model,
            "resume_builder": self.MODEL_RESUME_BUILDER or default_model,
            "resume_parser": self.MODEL_RESUME_PARSER or default_model,
            "ats_scanner": self.MODEL_ATS_SCANNER or default_model,
            "job_matching": self.MODEL_JOB_MATCHING or default_model,
            # Employer brains
            "job_parser": self.MODEL_JOB_PARSER or default_model,
            "jd_generator": self.MODEL_JD_GENERATOR or default_model,
            "recruiter": self.MODEL_RECRUITER or default_model,
            # Chatbot
            "chatbot": self.MODEL_CHATBOT or default_model,
            # Additional models from architecture doc
            "mistral": self.MODEL_MISTRAL or default_model,
            "gemma": self.MODEL_GEMMA or default_model,
            # Resume edit brain (section-specific AI edits)
            "resume_edit": self.MODEL_RESUME_EDIT or default_model,
            # Cover letter brain
            "cover_letter": self.MODEL_COVER_LETTER or default_model,
            # Embeddings
            "embedding": "nomic-embed-text",
        }
        if isinstance(self.OLLAMA_MODELS, dict) and self.OLLAMA_MODELS:
            resolved.update(self.OLLAMA_MODELS)
        self.OLLAMA_MODELS = resolved

    POSTGRES_HOST: str = os.getenv("POSTGRES_HOST", "localhost")
    POSTGRES_PORT: int = int(os.getenv("POSTGRES_PORT", "5432"))
    POSTGRES_DB: str = os.getenv("POSTGRES_DB", "zyncjobs_ai")
    POSTGRES_USER: str = os.getenv("POSTGRES_USER", "zyncjobs")
    POSTGRES_PASSWORD: str = os.getenv("POSTGRES_PASSWORD", "zyncjobs_pass")

    @property
    def DATABASE_URL(self) -> str:
        return f"postgresql+asyncpg://{self.POSTGRES_USER}:{self.POSTGRES_PASSWORD}@{self.POSTGRES_HOST}:{self.POSTGRES_PORT}/{self.POSTGRES_DB}"

    REDIS_HOST: str = os.getenv("REDIS_HOST", "localhost")
    REDIS_PORT: int = int(os.getenv("REDIS_PORT", "6379"))
    REDIS_DB: int = 0

    @property
    def REDIS_URL(self) -> str:
        return f"redis://{self.REDIS_HOST}:{self.REDIS_PORT}/{self.REDIS_DB}"

    QDRANT_HOST: str = os.getenv("QDRANT_HOST", "localhost")
    QDRANT_PORT: int = int(os.getenv("QDRANT_PORT", "6333"))
    QDRANT_GRPC_PORT: int = int(os.getenv("QDRANT_GRPC_PORT", "6334"))
    QDRANT_COLLECTION: str = "zyncjobs_knowledge"

    @property
    def QDRANT_URL(self) -> str:
        return f"http://{self.QDRANT_HOST}:{self.QDRANT_PORT}"

    JWT_SECRET_KEY: str = os.getenv("JWT_SECRET_KEY", "dev-secret-change-in-production")
    JWT_ALGORITHM: str = "HS256"
    JWT_ACCESS_TOKEN_EXPIRE_MINUTES: int = 60 * 24 * 7

    CHROMADB_PATH: str = "./chroma_db"
    CHROMADB_COLLECTION: str = "zyncjobs"

    RAG_TOP_K: int = 5
    RAG_RERANK_TOP_K: int = 3
    RAG_MAX_DISTANCE: float = 0.5
    RAG_FALLBACK_DISTANCE: float = 0.7
    RAG_MAX_CONTEXT_CHARS: int = 1500

    # AWS S3 — file storage for resumes, JD documents
    S3_BUCKET: str = os.getenv("S3_BUCKET", "zyncjobs.com")
    S3_REGION: str = os.getenv("S3_REGION", os.getenv("AWS_REGION", "ap-south-1"))
    S3_PREFIX: str = os.getenv("S3_PREFIX", "ai-service/")
    # AWS Textract — OCR for scanned PDFs and images (falls back to pdf-parse)
    TEXTRACT_ENABLED: bool = os.getenv("TEXTRACT_ENABLED", "true").lower() in ("1", "true", "yes")
    TEXTRACT_ROLE_ARN: str = os.getenv("TEXTRACT_ROLE_ARN", "")

    # Backend integration — calls ZyncJobs Node backend for data
    BACKEND_API_URL: str = os.getenv("BACKEND_API_URL", "http://localhost:5000")
    BACKEND_TIMEOUT: int = int(os.getenv("BACKEND_TIMEOUT", "30"))

    LOG_LEVEL: str = "INFO"
    LOG_FORMAT: str = "json"
    LOKI_URL: str = os.getenv("LOKI_URL", "http://localhost:3100")

    def configure_logging(self):
        """Configure structured JSON logging + Loki handler if available."""
        import logging
        import sys
        logging.basicConfig(
            level=getattr(logging, self.LOG_LEVEL, logging.INFO),
            format='{"time": "%(asctime)s", "level": "%(levelname)s", "name": "%(name)s", "msg": "%(message)s"}',
            stream=sys.stdout,
        )
        if self.LOKI_URL and self.LOKI_URL != "http://localhost:3100":
            try:
                import logging_loki  # python-logging-loki package
                loki_handler = logging_loki.LokiHandler(
                    url=f"{self.LOKI_URL}/loki/api/v1/push",
                    tags={"app": self.APP_NAME, "env": self.ENVIRONMENT},
                    version="1",
                )
                logging.getLogger().addHandler(loki_handler)
                logging.getLogger(__name__).info("Loki logging enabled: %s", self.LOKI_URL)
            except Exception as e:
                logging.getLogger(__name__).warning("Loki handler unavailable: %s", e)

    RATE_LIMIT_REQUESTS: int = 100
    RATE_LIMIT_WINDOW_SECONDS: int = 60
    RATE_LIMIT_ENABLED: bool = os.getenv("RATE_LIMIT_ENABLED", "true").lower() in ("1", "true", "yes")

    CORS_ORIGINS: list = os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000,http://localhost,http://localhost:80,https://zyncjobs.com,https://app.zyncjobs.com").split(",")

    class Config:
        env_file = str(_ENV_FILE)
        case_sensitive = True
        extra = "allow"


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()