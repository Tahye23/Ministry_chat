"""
services/rag_service.py
Pipeline RAG complet avec détection de follow-up intégrée.
"""
import uuid
import logging
from typing import List, Dict, Optional

from config import settings
from db.database import db_context
from services.vector_store import get_vector_store
from services.llm_service import get_llm_service
from services.followup_detector import is_followup

logger = logging.getLogger(__name__)


class RAGService:

    def __init__(self):
        self._vector_store = None
        self._llm_service = None
        self._anthropic_client = None

    @property
    def vector_store(self):
        if self._vector_store is None:
            self._vector_store = get_vector_store()
        return self._vector_store

    @property
    def llm(self):
        if self._llm_service is None:
            self._llm_service = get_llm_service()
        return self._llm_service

    @property
    def anthropic_client(self):
        if self._anthropic_client is None:
            try:
                import anthropic
                self._anthropic_client = anthropic.AsyncAnthropic()
            except Exception:
                pass
        return self._anthropic_client

    # ── Historique de session ──────────────────────────────────────────────
    def get_session_history(self, session_id: str, max_messages: int = None) -> List[Dict]:
        if max_messages is None:
            max_messages = settings.MAX_HISTORY
        try:
            with db_context() as (cur, conn):
                cur.execute(
                    """
                    SELECT role, content
                    FROM chat_sessions
                    WHERE session_id = %s
                    ORDER BY created_at DESC
                    LIMIT %s
                    """,
                    (session_id, max_messages),
                )
                rows = cur.fetchall()
            return [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]
        except Exception as e:
            logger.warning(f"⚠️  Impossible de récupérer l'historique ({session_id}): {e}")
            return []

    # ── Cache contexte en mémoire ──────────────────────────────────────────
    _last_context_cache: Dict[str, Dict] = {}

    def _cache_context(self, session_id: str, question: str, answer: str, chunks: List[Dict]):
        RAGService._last_context_cache[session_id] = {
            "question": question,
            "answer": answer,
            "chunks": chunks,
        }

    def _get_cached_context(self, session_id: str) -> Optional[Dict]:
        return RAGService._last_context_cache.get(session_id)

    # ── Sauvegarde de la conversation ─────────────────────────────────────
    def _save_turn(
        self,
        session_id: str,
        user_identifier: str,
        question: str,
        answer: str,
        chunk_ids: List[str],
        similarity_scores: List[float],
    ) -> None:
        try:
            with db_context() as (cur, conn):
                cur.execute(
                    """
                    INSERT INTO chat_sessions
                        (session_id, user_identifier, role, content)
                    VALUES (%s, %s, 'user', %s)
                    """,
                    (session_id, user_identifier, question),
                )
                cur.execute(
                    """
                    INSERT INTO chat_sessions
                        (session_id, user_identifier, role, content,
                         chunks_used, similarity_scores)
                    VALUES (%s, %s, 'assistant', %s, %s::uuid[], %s)
                    """,
                    (session_id, user_identifier, answer, chunk_ids or [], similarity_scores or []),
                )
        except Exception as e:
            logger.warning(f"⚠️  Sauvegarde session échouée : {e}")

    # ── Helpers ───────────────────────────────────────────────────────────
    def _build_sources(self, chunks: List[Dict]) -> List[Dict]:
        return [
            {
                "chunk_id":     str(c.get("chunk_id", "")),
                "doc_id":       c.get("doc_id", ""),
                "wilaya":       c.get("wilaya"),
                "section":      c.get("section"),
                "date_rapport": c.get("date_rapport"),
                "similarity":   round(float(c.get("similarity", 0.0)), 4),
                "excerpt":      c.get("chunk_text", "")[:150],
            }
            for c in chunks
        ]

    # ── Pipeline principal (async) ────────────────────────────────────────
    async def query(
        self,
        question: str,
        user_phone: str = "api_user",
        session_id: Optional[str] = None,
        filter_wilaya: Optional[str] = None,
        filter_section: Optional[str] = None,
        top_k: Optional[int] = None,
    ) -> Dict:
        if not session_id:
            session_id = str(uuid.uuid4())

        effective_top_k = top_k if top_k else settings.TOP_K

        logger.info(
            f"🔍 RAG query | session={session_id[:8]} | "
            f"wilaya={filter_wilaya} | section={filter_section} | "
            f"top_k={effective_top_k} | question={question[:80]}"
        )

        # ── Étape 1 : Historique + contexte caché ─────────────────────────
        history = self.get_session_history(session_id)
        cached  = self._get_cached_context(session_id)

        prev_question = cached["question"]      if cached else None
        prev_answer   = cached["answer"][:300]  if cached else None

        # ── Étape 2 : Détection follow-up (await direct, on est en async) ─
        followup, reason = await is_followup(
            message=question,
            prev_question=prev_question,
            prev_answer=prev_answer,
            use_llm_fallback=True,
            anthropic_client=self.anthropic_client,
        )
        logger.info(f"[Follow-up] {followup} | {reason}")

        # ── Branche A : FOLLOW-UP ─────────────────────────────────────────
        if followup and cached:
            logger.info("⚡ Court-circuit : réutilisation du contexte précédent")
            chunks = cached["chunks"]
            context_with_prev = [
                {"chunk_text": f"[Réponse précédente]\n{cached['answer']}", "similarity": 1.0}
            ] + chunks
            answer = self.llm.generate(
                question=question,
                context_chunks=context_with_prev,
                history=history,
            )

        # ── Branche B : NOUVELLE QUESTION ─────────────────────────────────
        else:
            logger.info("🔍 Pipeline RAG complet")
            chunks = self.vector_store.search(
                query=question,
                top_k=effective_top_k,
                filter_wilaya=filter_wilaya,
                filter_section=filter_section,
            )

            if not chunks:
                logger.warning(f"⚠️  Aucun chunk pertinent pour : {question[:60]}")
                answer = (
                    "لم أجد معلومات كافية في التقارير المتاحة للإجابة على سؤالك.\n"
                    "Je n'ai pas trouvé d'informations suffisantes dans les rapports disponibles."
                )
                self._save_turn(session_id, user_phone, question, answer, [], [])
                return {
                    "answer": answer,
                    "session_id": session_id,
                    "sources": [],
                    "chunks_used": 0,
                    "model_used": self.llm.provider_name,
                    "question": question,
                    "followup": False,
                }

            answer = self.llm.generate(
                question=question,
                context_chunks=chunks,
                history=history,
            )

        # ── Étape 3 : Mettre à jour le cache ──────────────────────────────
        self._cache_context(session_id, question, answer, chunks)

        # ── Étape 4 : Sauvegarder ─────────────────────────────────────────
        chunk_ids         = [str(c.get("chunk_id", "")) for c in chunks]
        similarity_scores = [float(c.get("similarity", 0.0)) for c in chunks]
        self._save_turn(session_id, user_phone, question, answer, chunk_ids, similarity_scores)

        logger.info(
            f"✅ Réponse générée | follow-up={followup} | "
            f"{len(chunks)} chunks | session={session_id[:8]}"
        )

        return {
            "answer":      answer,
            "session_id":  session_id,
            "sources":     self._build_sources(chunks),
            "chunks_used": len(chunks),
            "model_used":  self.llm.provider_name,
            "question":    question,
            "followup":    followup,
        }


# ── Singleton ──────────────────────────────────────────────────────────────
_rag_service: RAGService = None


def get_rag_service() -> RAGService:
    global _rag_service
    if _rag_service is None:
        _rag_service = RAGService()
    return _rag_service