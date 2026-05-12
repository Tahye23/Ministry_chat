"""
followup_detector.py
--------------------
Détecte si un message est un suivi (follow-up) d'une question précédente
afin d'éviter de relancer le pipeline RAG complet inutilement.

Stratégie :
  1. Heuristique rapide (0 coût) → si confiant → court-circuit immédiat
  2. LLM léger (claude-haiku) → si l'heuristique est ambiguë
"""

import re
from typing import Optional

# ── Mots/patterns qui signalent presque toujours un follow-up ─────────────────
FOLLOWUP_PATTERNS = [
    r"^et (dans|pour|avec|sur|en|au|aux|les|ces|ceux|celui)\b",
    r"^(et|mais|alors|donc|aussi|sinon|par ailleurs|de plus|en plus)\b",
    r"^(qu'en est-il|qu'est-ce qui|lesquels?|laquelle|ceux-là|celles-là)\b",
    r"^(parle[mz]?-?en|développe|explique|précise|donne plus|dis m'en plus|approfondis)\b",
    r"\b(là-bas|ceux-ci|ces derniers?|ce quartier|cet endroit|cette zone|cette région)\b",
    r"^(pourquoi|comment|depuis quand|combien|à quel point)\b.{0,40}\?$",
    r"^(même chose|idem|pareil)\b",
    r"^\?+$",
    r"^(ok|d'accord|compris|je vois)[,.]?\s*(et|mais|alors|donc)\b",
]

# ── Patterns qui signalent presque toujours une NOUVELLE question ──────────────
NEW_QUESTION_PATTERNS = [
    r"^(qu[' ]est-?ce que|c'est quoi|définition|explique-moi ce qu'est)\b",
    r"^quels? (sont|étaient|seront) (les |l[ea] )\w+ (à|au|en|dans) \w+",
    r"^(parle[mz]?-?moi de|dis-moi|informe-moi sur|renseigne-moi sur)\b",
    r"^(je veux savoir|j'aimerais comprendre|pouvez-vous m'expliquer)\b",
]

FOLLOWUP_WORDS = {
    "et", "mais", "aussi", "donc", "alors", "cependant", "toutefois",
    "néanmoins", "ensuite", "enfin", "sinon", "par contre",
}

DEMONSTRATIVE_REFS = {
    "celui-ci", "celle-ci", "ceux-ci", "celles-ci", "cela", "ça",
    "ce", "cette", "ces", "là", "là-bas", "y",
}


def _check_patterns(text: str, patterns: list[str]) -> bool:
    t = text.strip().lower()
    return any(re.search(p, t) for p in patterns)


def _heuristic_score(message: str, prev_answer: Optional[str]) -> Optional[bool]:
    """
    Retourne :
      True  → follow-up certain (score heuristique confiant)
      False → nouvelle question certaine
      None  → ambigu, déléguer au LLM
    """
    msg = message.strip()
    words = msg.lower().split()

    # Trop court + pas de contexte précédent → ambigu
    if not prev_answer:
        return None

    # Question très courte avec référence démonstrative → follow-up sûr
    if len(words) <= 6 and DEMONSTRATIVE_REFS.intersection(set(words)):
        return True

    # Pattern de follow-up explicite
    if _check_patterns(msg, FOLLOWUP_PATTERNS):
        return True

    # Pattern de nouvelle question explicite
    if _check_patterns(msg, NEW_QUESTION_PATTERNS):
        return False

    # Commence par un mot de liaison → probablement follow-up
    if words and words[0] in FOLLOWUP_WORDS:
        return True

    # Question longue et autonome (> 8 mots, pas de référence floue) → nouvelle question
    if len(words) > 8 and not DEMONSTRATIVE_REFS.intersection(set(words)):
        return False

    return None  # ambigu


async def is_followup(
    message: str,
    prev_question: Optional[str],
    prev_answer: Optional[str],
    use_llm_fallback: bool = True,
    anthropic_client=None,
) -> tuple[bool, str]:
    """
    Retourne (is_followup: bool, reason: str).

    Paramètres
    ----------
    message          : Question actuelle de l'utilisateur
    prev_question    : Dernière question posée (peut être None)
    prev_answer      : Dernier extrait de réponse RAG (peut être None)
    use_llm_fallback : Si True, appelle Haiku quand l'heuristique est ambiguë
    anthropic_client : Instance anthropic.AsyncAnthropic (requis si use_llm_fallback)
    """
    if not prev_question or not prev_answer:
        return False, "Aucun historique disponible"

    # ── Étape 1 : heuristique rapide ─────────────────────────────────────────
    score = _heuristic_score(message, prev_answer)
    if score is True:
        return True, "Heuristique : follow-up détecté"
    if score is False:
        return False, "Heuristique : nouvelle question détectée"

    # ── Étape 2 : LLM léger (Haiku) ──────────────────────────────────────────
    if not use_llm_fallback or anthropic_client is None:
        return False, "Heuristique ambiguë, fallback désactivé → nouvelle question par défaut"

    prompt = f"""Tu es un classificateur binaire. Réponds UNIQUEMENT par "SUIVI" ou "NOUVELLE".

Question précédente : {prev_question}
Résumé de la réponse précédente : {prev_answer[:300]}
Nouvelle question : {message}

La nouvelle question est-elle un suivi direct de la question précédente, ou une nouvelle question indépendante ?
"""

    try:
        response = await anthropic_client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=10,
            messages=[{"role": "user", "content": prompt}],
        )
        label = response.content[0].text.strip().upper()
        if "SUIVI" in label:
            return True, "LLM Haiku : follow-up"
        return False, "LLM Haiku : nouvelle question"
    except Exception as e:
        return False, f"Erreur LLM : {e} → nouvelle question par défaut"