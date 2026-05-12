"""
api/routes/chat.py
POST /chat/query — Interroger le système RAG
"""
import logging
from fastapi import APIRouter, HTTPException

from models.schemas import ChatRequest, ChatResponse
from services.rag_service import get_rag_service

router = APIRouter()
logger = logging.getLogger(__name__)


@router.post("/query", response_model=ChatResponse)
async def query_chatbot(request: ChatRequest):
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="La question ne peut pas être vide.")

    try:
        rag = get_rag_service()
        result = await rag.query(          # ← await ici
            question=request.question,
            user_phone=request.user_phone,
            session_id=request.session_id,
            filter_wilaya=request.filter_wilaya,
            filter_section=request.filter_section,
            top_k=request.top_k,
        )
        return ChatResponse(**result)

    except Exception as e:
        logger.error(f"❌ Erreur RAG : {e}")
        raise HTTPException(status_code=500, detail=f"Erreur lors du traitement : {str(e)}")