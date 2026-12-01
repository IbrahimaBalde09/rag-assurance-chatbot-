"""Configuration centralisée de l'application.

Toutes les variables d'environnement sont validées ici via pydantic-settings.
Ne jamais lire os.environ directement ailleurs dans le code : passer par `get_settings()`.
"""
from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- App ---
    app_name: str = "RAG Assurance Chatbot"
    environment: str = Field(default="development")  # development | production
    debug: bool = Field(default=True)
    log_level: str = Field(default="INFO")

    # --- Sécurité / API ---
    secret_key: str = Field(default="unsafe-dev-key-change-me")
    allowed_origins: str = Field(default="http://localhost:8000,http://127.0.0.1:8000")
    rate_limit_per_minute: int = Field(default=20)
    # Origines autorisées à intégrer l'app en iframe (ex: le portfolio), séparées par des espaces.
    frame_ancestors: str = Field(default="")
    # Protection du budget OpenAI sur une démo publique : limite par IP et
    # plafond global de requêtes LLM par jour (remis à zéro à minuit UTC).
    rate_limit_per_day: int = Field(default=60)
    daily_request_limit: int = Field(default=400)

    # --- OpenAI ---
    openai_api_key: str = Field(default="")
    llm_model: str = Field(default="gpt-4o-mini")
    llm_temperature_context: float = Field(default=0.1)
    llm_temperature_general: float = Field(default=0.3)
    llm_max_tokens: int = Field(default=700)
    llm_timeout_seconds: float = Field(default=30.0)
    # Nombre d'échanges précédents réinjectés dans le prompt (mémoire conversationnelle)
    history_turns: int = Field(default=3)

    # --- Base de données (historique des conversations) ---
    database_url: str = Field(default=f"sqlite:///{BASE_DIR / 'data' / 'app.db'}")

    # --- RAG / ingestion ---
    raw_data_dir: Path = BASE_DIR / "data" / "raw"
    processed_data_dir: Path = BASE_DIR / "data" / "processed"
    vectorstore_dir: Path = BASE_DIR / "data" / "vectorstore"

    embedding_model: str = Field(default="sentence-transformers/all-MiniLM-L6-v2")
    chunk_size_tokens: int = Field(default=180)
    chunk_overlap_tokens: int = Field(default=30)
    top_k: int = Field(default=5)
    min_relevance_score: float = Field(default=0.35)

    @property
    def allowed_origins_list(self) -> list[str]:
        return [o.strip() for o in self.allowed_origins.split(",") if o.strip()]

    @property
    def is_production(self) -> bool:
        return self.environment.lower() == "production"


@lru_cache
def get_settings() -> Settings:
    return Settings()
