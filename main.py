"""
main.py - Point d'entrée FastAPI
Système RAG - Ministère de l'Intérieur (Mauritanie)
"""
import logging
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

from config import settings
from db.database import init_database, test_connection
from api.routes.documents import router as documents_router
from api.routes.chat import router as chat_router
from api.routes.health import router as health_router

# ── Logging ────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=getattr(logging, settings.LOG_LEVEL),
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# ── Lifespan (startup / shutdown) ──────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Démarrage du système RAG - Ministère de l'Intérieur")
    if test_connection():
        logger.info("Base de données connectée")
    else:
        logger.warning("Impossible de se connecter à la base de données")
    yield
    logger.info(" Arrêt du serveur")


# ── Application FastAPI ────────────────────────────────────────────────────
app = FastAPI(
    title="Ministry RAG Chatbot",
    description="Système de recherche documentaire RAG pour le Ministère de l'Intérieur",
    version="2.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Routeurs ────────────────────────────────────────────────────────────────
app.include_router(health_router,    prefix="",           tags=["Health"])
app.include_router(documents_router, prefix="/documents", tags=["Documents"])
app.include_router(chat_router,      prefix="/chat",      tags=["Chat"])


if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=settings.PORT,
        reload=settings.DEBUG,
        log_level=settings.LOG_LEVEL.lower(),
    )