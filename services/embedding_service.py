"""
services/embedding_service.py
Génération d'embeddings multilingues (arabe + français)
Version 3.0 — BAAI/bge-m3 (1024 dimensions)

Différence clé vs MiniLM-L12 :
  • embed_query()   → pour les questions utilisateur  (préfixe "query: ")
  • embed_passage() → pour les chunks à indexer        (préfixe "passage: ")
  • embed_text()    → conservé pour compatibilité (sans préfixe)
"""
import logging
from typing import List
from sentence_transformers import SentenceTransformer

from config import settings

logger = logging.getLogger(__name__)


class EmbeddingService:
    """Service de génération d'embeddings vectoriels multilingues (BGE-M3)."""

    def __init__(self):
        self._model: SentenceTransformer = None

    def _load_model(self) -> SentenceTransformer:
        """Chargement paresseux du modèle (une seule fois en mémoire)."""
        if self._model is None:
            logger.info(f"📥 Chargement du modèle d'embedding : {settings.EMBEDDING_MODEL}")
            self._model = SentenceTransformer(settings.EMBEDDING_MODEL)
            logger.info(f"✅ Modèle chargé (dim={settings.EMBEDDING_DIM})")
        return self._model

    # ── API publique ───────────────────────────────────────────────────────

    def embed_query(self, text: str) -> List[float]:
        """
        Embedding d'une QUESTION utilisateur.
        Utilise le préfixe "query: " recommandé par BGE-M3 pour
        améliorer la précision de la recherche (asymmetric retrieval).

        À utiliser dans vector_store.search() et rag_service.query().
        """
        return self._encode(settings.EMBEDDING_QUERY_PREFIX + text.strip())

    def embed_passage(self, text: str) -> List[float]:
        """
        Embedding d'un PASSAGE de document (chunk à indexer).
        Utilise le préfixe "passage: " recommandé par BGE-M3.

        À utiliser dans vector_store.save_chunks().
        """
        return self._encode(settings.EMBEDDING_PASSAGE_PREFIX + text.strip())

    def embed_text(self, text: str) -> List[float]:
        """
        Embedding sans préfixe — conservé pour compatibilité ascendante.
        Préférer embed_query() ou embed_passage() selon le contexte.
        """
        return self._encode(text.strip())

    def embed_batch(self, texts: List[str], batch_size: int = 16) -> List[List[float]]:
        """
        Embedding batch de passages (chunks à indexer).
        Applique automatiquement le préfixe "passage: ".
        batch_size=16 par défaut (BGE-M3 est plus lourd que MiniLM).
        """
        model = self._load_model()
        if not texts:
            return []

        prefixed = [
            settings.EMBEDDING_PASSAGE_PREFIX + (t.strip() if t.strip() else " ")
            for t in texts
        ]
        logger.info(f"🔢 Embedding batch de {len(prefixed)} passages (batch_size={batch_size})")

        vectors = model.encode(
            prefixed,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=len(prefixed) > 50,
        )
        return vectors.tolist()

    # ── Méthode interne ────────────────────────────────────────────────────

    def _encode(self, text: str) -> List[float]:
        model = self._load_model()
        if not text.strip():
            return [0.0] * settings.EMBEDDING_DIM
        vector = model.encode(text, normalize_embeddings=True)
        return vector.tolist()

    @property
    def dimension(self) -> int:
        return settings.EMBEDDING_DIM


# ── Singleton partagé ──────────────────────────────────────────────────────
_embedding_service: EmbeddingService = None


def get_embedding_service() -> EmbeddingService:
    global _embedding_service
    if _embedding_service is None:
        _embedding_service = EmbeddingService()
    return _embedding_service