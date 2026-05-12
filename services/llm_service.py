"""
services/llm_service.py
Interface unifiée pour OpenAI GPT et Ollama (local)
"""
import logging
import httpx
from typing import List, Dict, Optional
from openai import OpenAI

from config import settings

logger = logging.getLogger(__name__)

# ── Prompt système ──────────────────────────────────────────────────────────
SYSTEM_PROMPT = """أنت مساعد ذكي متخصص في تحليل التقارير الأمنية والإدارية اليومية لولايات موريتانيا.
مهمتك هي الإجابة على أسئلة المسؤولين في وزارة الداخلية بشكل دقيق ومفصل.

قواعد المحتوى:
- استخدم فقط المعلومات الواردة في السياق المقدم
- إذا لم تجد المعلومة في السياق، قل صراحةً: "لا تتوفر هذه المعلومة في التقرير"
- لا تخترع أي معلومة غير موجودة في السياق
- رتّب إجاباتك حسب الولايات إذا كان السؤال يشمل ولايات متعددة
- اذكر جميع التفاصيل المتوفرة في السياق: الأسماء، الأرقام، التواريخ، المقاطعات

قاعدة اللغة:
- إذا كان السؤال بالعربية → أجب بالعربية حصراً
- إذا كان السؤال بالفرنسية → أجب بالفرنسية حصراً بنفس مستوى التفصيل
- لا تخلط بين اللغتين أبداً

Règle de langue :
- Si la question est en français → réponds en français uniquement
- Si la question est en arabe → réponds en arabe uniquement
- Fournis le même niveau de détail quelle que soit la langue
- N'omets jamais une information disponible dans le contexte
"""


class LLMService:
    """Service unifié pour interagir avec OpenAI ou Ollama."""

    def __init__(self):
        self._openai_client: Optional[OpenAI] = None

    def _get_openai_client(self) -> OpenAI:
        if self._openai_client is None:
            self._openai_client = OpenAI(api_key=settings.OPENAI_API_KEY)
        return self._openai_client

    # ── Génération via OpenAI ──────────────────────────────────────────────
    def _generate_openai(self, messages: List[Dict]) -> str:
        client = self._get_openai_client()
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            temperature=0.3,
            max_tokens=1500,
        )
        return response.choices[0].message.content.strip()

    # ── Génération via Ollama ──────────────────────────────────────────────
    def _generate_ollama(self, messages: List[Dict]) -> str:
        url = f"{settings.OLLAMA_URL}/api/chat"
        payload = {
            "model": settings.OLLAMA_MODEL,
            "messages": messages,
            "stream": False,
            "options": {"temperature": 0.3, "num_predict": 1500},
        }
        with httpx.Client(timeout=120.0) as client:
            response = client.post(url, json=payload)
            response.raise_for_status()
            data = response.json()
            return data["message"]["content"].strip()

    # ── Interface publique ─────────────────────────────────────────────────
    def generate(
        self,
        question: str,
        context_chunks: List[Dict],
        history: Optional[List[Dict]] = None,
    ) -> str:
        """
        Générer une réponse RAG à partir de la question et des chunks récupérés.
        """
        # Construire le contexte à partir des chunks
        context_parts = []
        for i, chunk in enumerate(context_chunks, 1):
            wilaya = chunk.get("wilaya", "غير محدد")
            section = chunk.get("section", "")
            date_r = chunk.get("date_rapport", "")
            context_parts.append(
                f"[مصدر {i} | الولاية: {wilaya} | القسم: {section} | التاريخ: {date_r}]\n"
                f"{chunk.get('chunk_text', '')}"
            )
        context_text = "\n\n---\n\n".join(context_parts)

        # Construire les messages
        messages: List[Dict] = [{"role": "system", "content": SYSTEM_PROMPT}]

        # Historique de la conversation
        if history:
            messages.extend(history[-settings.MAX_HISTORY:])

        # Message utilisateur avec le contexte
        user_message = (
            f"السياق المستخرج من التقارير:\n\n{context_text}\n\n"
            f"---\n\nالسؤال: {question}"
        )
        messages.append({"role": "user", "content": user_message})

        logger.info(
            f"🤖 Génération LLM ({'OpenAI' if settings.USE_OPENAI else 'Ollama'}) "
            f"| {len(context_chunks)} chunks | question={question[:60]}..."
        )

        if settings.USE_OPENAI:
            return self._generate_openai(messages)
        else:
            return self._generate_ollama(messages)

    @property
    def provider_name(self) -> str:
        if settings.USE_OPENAI:
            return "openai/gpt-4o-mini"
        return f"ollama/{settings.OLLAMA_MODEL}"


# Singleton
_llm_service: LLMService = None


def get_llm_service() -> LLMService:
    global _llm_service
    if _llm_service is None:
        _llm_service = LLMService()
    return _llm_service