"""
api/routes/health.py
GET /health — Vérification de l'état du système
"""
import logging
from datetime import datetime
from fastapi import APIRouter

from config import settings
from models.schemas import HealthResponse
from db.database import test_connection

router = APIRouter()
logger = logging.getLogger(__name__)


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """
    Vérifier l'état du système :
    - Connexion à la base de données PostgreSQL
    - Configuration du fournisseur LLM
    - Modèle d'embedding utilisé
    """
    db_status = "ok" if test_connection() else "error"
    llm_provider = "openai/gpt-4o-mini" if settings.USE_OPENAI else f"ollama/{settings.OLLAMA_MODEL}"

    return HealthResponse(
        status="ok" if db_status == "ok" else "degraded",
        version="2.0.0",
        database=db_status,
        llm_provider=llm_provider,
        embedding_model=settings.EMBEDDING_MODEL,
        timestamp=datetime.utcnow(),
    )


@router.get("/", include_in_schema=False)
async def root():
    return {
        "service": "Ministry RAG Chatbot",
        "version": "2.0.0",
        "docs": "/docs",
    }