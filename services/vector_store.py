"""
services/vector_store.py
Stockage et recherche vectorielle dans PostgreSQL + pgvector
Version 3.0 — BGE-M3 (1024D) + préfixes query/passage
"""
import logging
from typing import List, Dict, Optional
from psycopg2.extras import execute_values

from db.database import DBContext
from services.embedding_service import get_embedding_service

logger = logging.getLogger(__name__)


class VectorStore:
    """Interface entre l'application et pgvector (PostgreSQL)."""

    # ── Insertion d'un document ────────────────────────────────────────────
    def save_document(self, doc_data: Dict) -> str:
        """
        Insérer (ou mettre à jour) un document dans la table `documents`.
        Retourne le doc_id.
        """
        with DBContext() as (cur, conn):
            cur.execute(
                """
                INSERT INTO documents
                    (doc_id, filename, sender_phone, wilaya, date_rapport, raw_text, cleaned_text, status)
                VALUES
                    (%(doc_id)s, %(filename)s, %(sender_phone)s, %(wilaya)s,
                     %(date_rapport)s, %(raw_text)s, %(cleaned_text)s, 'processed')
                ON CONFLICT (doc_id) DO UPDATE SET
                    filename     = EXCLUDED.filename,
                    cleaned_text = EXCLUDED.cleaned_text,
                    updated_at   = NOW()
                """,
                doc_data,
            )
        logger.info(f"💾 Document sauvegardé : {doc_data['doc_id']}")
        return doc_data["doc_id"]

    # ── Insertion des chunks vectorisés ───────────────────────────────────
    def save_chunks(self, chunks: List[Dict]) -> int:
        """
        Générer les embeddings (avec préfixe "passage:") et insérer
        tous les chunks en une transaction.
        Retourne le nombre de chunks insérés.
        """
        if not chunks:
            return 0

        embedding_svc = get_embedding_service()
        texts = [c["chunk_text"] for c in chunks]

        # embed_batch() applique automatiquement le préfixe "passage: "
        vectors = embedding_svc.embed_batch(texts)

        rows = [
            (
                c["doc_id"],
                c["chunk_index"],
                c["chunk_text"],
                c.get("wilaya"),
                c.get("section"),
                c.get("moughataa"),
                vectors[i],
                c.get("token_count"),
            )
            for i, c in enumerate(chunks)
        ]

        with DBContext() as (cur, conn):
            cur.execute("DELETE FROM document_chunks WHERE doc_id = %s", (chunks[0]["doc_id"],))
            execute_values(
                cur,
                """
                INSERT INTO document_chunks
                    (doc_id, chunk_index, chunk_text, wilaya, section, moughataa, embedding, token_count)
                VALUES %s
                """,
                rows,
            )

        logger.info(f"✅ {len(rows)} chunks insérés pour doc_id={chunks[0]['doc_id']}")
        return len(rows)

    # ── Recherche sémantique ───────────────────────────────────────────────
    def search(
        self,
        query: str,
        top_k: int = 5,
        filter_wilaya: Optional[str] = None,
        filter_section: Optional[str] = None,
    ) -> List[Dict]:
        """
        Recherche vectorielle cosinus avec filtres optionnels.
        Utilise embed_query() (préfixe "query: ") pour encoder la question —
        asymmetric retrieval recommandé par BGE-M3.
        """
        embedding_svc = get_embedding_service()

        # ← était embed_text() : pas de préfixe → moins précis avec BGE-M3
        query_vector = embedding_svc.embed_query(query)

        with DBContext() as (cur, conn):
            cur.execute(
                "SELECT * FROM search_chunks(%s::vector, %s, %s, %s)",
                (query_vector, top_k, filter_wilaya, filter_section),
            )
            results = cur.fetchall()

        return [dict(r) for r in results]

    # ── Comptage et listes ─────────────────────────────────────────────────
    def get_document_count(self) -> int:
        with DBContext() as (cur, conn):
            cur.execute("SELECT COUNT(*) AS n FROM documents")
            return cur.fetchone()["n"]

    def get_chunk_count(self) -> int:
        with DBContext() as (cur, conn):
            cur.execute("SELECT COUNT(*) AS n FROM document_chunks")
            return cur.fetchone()["n"]

    def list_documents(self, limit: int = 50, offset: int = 0) -> List[Dict]:
        with DBContext() as (cur, conn):
            cur.execute(
                """
                SELECT d.*, COUNT(dc.id) AS chunks_count
                FROM documents d
                LEFT JOIN document_chunks dc ON d.doc_id = dc.doc_id
                GROUP BY d.id
                ORDER BY d.created_at DESC
                LIMIT %s OFFSET %s
                """,
                (limit, offset),
            )
            return [dict(r) for r in cur.fetchall()]

    def document_exists(self, doc_id: str) -> bool:
        with DBContext() as (cur, conn):
            cur.execute("SELECT 1 FROM documents WHERE doc_id = %s", (doc_id,))
            return cur.fetchone() is not None


# ── Singleton ──────────────────────────────────────────────────────────────
_vector_store: VectorStore = None


def get_vector_store() -> VectorStore:
    global _vector_store
    if _vector_store is None:
        _vector_store = VectorStore()
    return _vector_store