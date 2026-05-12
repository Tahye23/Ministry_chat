"""
 Configuration centralisée du système RAG
 Version 3.0 — BGE-M3 (1024D)
"""
import os
from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    # ── PostgreSQL + pgvector ──────────────────────────────────────────────
    DB_HOST: str = "localhost"
    DB_PORT: int = 5433
    DB_NAME: str = "ministry_rag"
    DB_USER: str = "backend"
    DB_PASSWORD: str = "backend"

    # ── WhatsApp Meta API (désactivé pour les tests Postman) ──────────────
    WHATSAPP_TOKEN: str = ""
    WHATSAPP_PHONE_ID: str = ""
    VERIFY_TOKEN: str = "ministry_secret_2026"

    # ── LLM ───────────────────────────────────────────────────────────────
    USE_OPENAI: bool = True
    OPENAI_API_KEY: str = ""
    OPENAI_MODEL: str = "gpt-4o-mini"
    OLLAMA_URL: str = "http://localhost:11434"
    OLLAMA_MODEL: str = "llama3.1"

    # ── Embeddings — BAAI/bge-m3 (1024D, arabe + français) ───────────────
  
    EMBEDDING_MODEL: str = "BAAI/bge-m3"
    EMBEDDING_DIM: int = 1024                  

    # Préfixes BGE-M3 : améliore la précision en distinguant
    # les requêtes utilisateur des passages de documents.
    # Utiliser embed_query() pour les questions, embed_passage() pour les chunks.
    EMBEDDING_QUERY_PREFIX: str = "query: "
    EMBEDDING_PASSAGE_PREFIX: str = "passage: "

    # ── RAG ───────────────────────────────────────────────────────────────
    CHUNK_SIZE: int = 600           
    CHUNK_OVERLAP: int = 80
    TOP_K: int = 5
    MAX_HISTORY: int = 8
    MIN_SIMILARITY: float = 0.3

    # ── Application ───────────────────────────────────────────────────────
    PORT: int = 8000
    DEBUG: bool = True
    LOG_LEVEL: str = "INFO"
    SECRET_KEY: str = "changez_en_production_wilaya_system_2024"
    MAX_FILE_SIZE_MB: int = 50
    UPLOAD_DIR: str = "uploads"

    @property
    def DATABASE_URL(self) -> str:
        return (
            f"postgresql://{self.DB_USER}:{self.DB_PASSWORD}"
            f"@{self.DB_HOST}:{self.DB_PORT}/{self.DB_NAME}"
        )

    @property
    def WHATSAPP_API_URL(self) -> str:
        return f"https://graph.facebook.com/v19.0/{self.WHATSAPP_PHONE_ID}/messages"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


@lru_cache()
def get_settings() -> Settings:
    return Settings()


settings = get_settings()