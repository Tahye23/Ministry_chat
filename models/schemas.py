"""
models/schemas.py - Modèles Pydantic pour validation des données
"""
from pydantic import BaseModel, Field
from typing import Optional, List
from datetime import date, datetime
from uuid import UUID


# ── Documents ──────────────────────────────────────────────────────────────

class DocumentUploadResponse(BaseModel):
    doc_id: str
    filename: str
    wilaya: Optional[str] = None
    date_rapport: Optional[date] = None
    chunks_count: int
    status: str = "processed"
    message: str


class DocumentInfo(BaseModel):
    doc_id: str
    filename: str
    wilaya: Optional[str]
    date_rapport: Optional[date]
    status: str
    created_at: datetime
    chunks_count: Optional[int] = None


class DocumentListResponse(BaseModel):
    total: int
    documents: List[DocumentInfo]


# ── Chat ───────────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=2000, description="Question en arabe ou français")
    session_id: Optional[str] = Field(None, description="ID de session pour l'historique")
    user_phone: str = Field(default="api_user", description="Numéro de téléphone ou identifiant utilisateur")
    filter_wilaya: Optional[str] = Field(None, description="Filtrer par wilaya")
    filter_section: Optional[str] = Field(None, description="Filtrer par section (securite, administrative, etc.)")
    top_k: Optional[int] = Field(None, ge=1, le=20, description="Nombre de chunks à récupérer")


class ChunkSource(BaseModel):
    chunk_id: str
    doc_id: str
    wilaya: Optional[str]
    section: Optional[str]
    date_rapport: Optional[date]
    similarity: float
    excerpt: str = Field(..., description="Extrait du chunk (150 premiers caractères)")


class ChatResponse(BaseModel):
    answer: str
    session_id: str
    sources: List[ChunkSource]
    chunks_used: int
    model_used: str
    question: str


# ── Health ─────────────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str
    version: str
    database: str
    llm_provider: str
    embedding_model: str
    timestamp: datetime


# ── Erreurs ────────────────────────────────────────────────────────────────

class ErrorResponse(BaseModel):
    error: str
    detail: Optional[str] = None
    code: int