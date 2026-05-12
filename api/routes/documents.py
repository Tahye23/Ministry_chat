"""
api/routes/documents.py
POST /documents/upload  — Téléverser et traiter un document DOCX
GET  /documents/        — Lister les documents indexés
"""
import os
import logging
import tempfile
from fastapi import APIRouter, UploadFile, File, Form, HTTPException, Query
from typing import Optional

from config import settings
from models.schemas import DocumentUploadResponse, DocumentListResponse
from services.document_processor import DocumentProcessor
from services.vector_store import get_vector_store

router = APIRouter()
logger = logging.getLogger(__name__)

processor = DocumentProcessor()
ALLOWED_EXTENSIONS = {".docx"}


@router.post("/upload", response_model=DocumentUploadResponse, status_code=201)
async def upload_document(
    file: UploadFile = File(..., description="Fichier DOCX (rapport quotidien)"),
    sender_phone: str = Form(default="upload_api", description="Numéro de téléphone ou identifiant de l'expéditeur"),
):
    """
    Uploader un document Word (.docx) et l'indexer dans le système RAG.

    - Extraction du texte (paragraphes + tableaux)
    - Nettoyage du texte arabe
    - Découpage en chunks sémantiques par wilaya/section
    - Génération des embeddings et stockage dans pgvector
    """
    # Vérifier l'extension
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Format non supporté : {ext}. Seuls les fichiers .docx sont acceptés."
        )

    # Lire le fichier
    file_bytes = await file.read()

    # Vérifier la taille
    max_bytes = settings.MAX_FILE_SIZE_MB * 1024 * 1024
    if len(file_bytes) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"Fichier trop volumineux. Maximum : {settings.MAX_FILE_SIZE_MB} MB"
        )

    # Sauvegarder temporairement
    with tempfile.NamedTemporaryFile(suffix=".docx", delete=False) as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name

    try:
        # Traitement
        result = processor.process(tmp_path, file_bytes, sender_phone)
        vector_store = get_vector_store()

        # Vérifier si le document existe déjà
        if vector_store.document_exists(result["doc_id"]):
            logger.info(f"♻️  Document déjà existant, mise à jour : {result['doc_id']}")

        # Sauvegarder
        vector_store.save_document({
            "doc_id":       result["doc_id"],
            "filename":     result["filename"],
            "sender_phone": result["sender_phone"],
            "wilaya":       result["wilaya"],
            "date_rapport": result["date_rapport"],
            "raw_text":     result["raw_text"],
            "cleaned_text": result["cleaned_text"],
        })
        chunks_count = vector_store.save_chunks(result["chunks"])

        logger.info(
            f"✅ Document traité : {result['filename']} | "
            f"{chunks_count} chunks | wilaya={result['wilaya']}"
        )

        return DocumentUploadResponse(
            doc_id=result["doc_id"],
            filename=result["filename"],
            wilaya=result["wilaya"],
            date_rapport=result["date_rapport"],
            chunks_count=chunks_count,
            status="processed",
            message=f"Document traité et indexé avec succès ({chunks_count} segments créés).",
        )

    except Exception as e:
        logger.error(f"❌ Erreur traitement document : {e}")
        raise HTTPException(status_code=500, detail=f"Erreur lors du traitement : {str(e)}")
    finally:
        os.unlink(tmp_path)


@router.get("/", response_model=DocumentListResponse)
async def list_documents(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
):
    """Lister tous les documents indexés dans la base de données."""
    vector_store = get_vector_store()
    documents = vector_store.list_documents(limit=limit, offset=offset)
    total = vector_store.get_document_count()
    return DocumentListResponse(total=total, documents=documents)