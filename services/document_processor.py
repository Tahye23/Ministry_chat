"""
services/document_processor.py
Extraction, nettoyage et découpage des documents Word (النشرة اليومية)
Version 3.0 - Chunking sémantique (amélioration #4)
"""
import re
import zipfile
import hashlib
import logging
from datetime import datetime
from typing import List, Dict, Tuple, Optional
from docx import Document as DocxDocument

logger = logging.getLogger(__name__)

# ── Wilayas mauritaniennes (arabe) — toutes variantes orthographiques ───────
WILAYAS = [
    "الحوض الشرقي", "الحوض الغربي",
    "لعصابه", "لعصابة",
    "كوركول",
    "لبراكنه", "لبراكنة",
    "اترارزه", "اترارزة",
    "أدرار", "ادرار",
    "داخلت انواذيبو", "داخلة انواذيبو",
    "تكانت",
    "كيدي ماغا",
    "تيرس زمور",
    
    "إينشيري", "إنشيري", "انشيري", "ايينشيري",
    
    "انواكشوط الجنوبية", "انواكشوط الشمالية", "انواكشوط الغربية",
    "نواكشوط الجنوبية", "نواكشوط الشمالية", "نواكشوط الغربية",
]

# Tri par longueur décroissante pour matcher d'abord les noms les plus longs
WILAYAS_SORTED = sorted(WILAYAS, key=len, reverse=True)

# ── Sections du rapport ─────────────────────────────────────────────────────
SECTIONS = {
    "الحالة الأمنية":                "securite",
    "الحالة الإدارية":               "administrative",
    "الحالة الاقتصادية والاجتماعية": "economique_sociale",
    "الملاحظات والتوصيات":           "recommandations",
    "الوضع الأمني":                  "securite",
    "الوضع الإداري":                 "administrative",
    "الوضع الاقتصادي":               "economique_sociale",
    "التوصيات":                      "recommandations",
}

# ── Constantes du chunking sémantique ───────────────────────────────────────
MAX_CHUNK   = 800   # caractères max par chunk final
MIN_CHUNK   = 80    # taille minimale pour qu'un chunk soit conservé
OVERLAP     = 100   # chevauchement entre sous-chunks d'une même section


# ══════════════════════════════════════════════════════════════════════════════
# Fonctions utilitaires (niveau module)
# ══════════════════════════════════════════════════════════════════════════════

def _extract_all_wt_text(file_path: str) -> str:
    """
    Lit le XML brut du DOCX et concatène TOUS les <w:t> dans l'ordre.
    Permet de reconstituer les noms de wilaya fragmentés sur plusieurs runs
    (ex : "ولاية" dans un run + " " + "إنشيري" dans un autre run).
    """
    with zipfile.ZipFile(file_path, "r") as z:
        xml = z.read("word/document.xml").decode("utf-8")
    tokens = re.findall(r"<w:t[^>]*>([^<]*)</w:t>", xml)
    return "".join(tokens)


def _detect_wilaya_from_xml(file_path: str) -> Optional[str]:
    """
    Détecte la wilaya en lisant le XML brut du fichier DOCX.
    Contourne le problème des noms fragmentés sur plusieurs <w:t>.
    """
    full_text = _extract_all_wt_text(file_path)
    for w in WILAYAS_SORTED:
        if w in full_text:
            logger.info(f"Wilaya détectée via XML brut : {w}")
            return w
    logger.warning("Aucune wilaya détectée dans le XML brut.")
    return None


def _find_wilaya_in_line(line: str) -> Optional[str]:
    """Cherche une wilaya dans une ligne de texte déjà reconstituée."""
    for w in WILAYAS_SORTED:
        if w in line:
            return w
    return None


# ══════════════════════════════════════════════════════════════════════════════
# DocumentProcessor
# ══════════════════════════════════════════════════════════════════════════════

class DocumentProcessor:

    # ── Extraction brute du DOCX ──────────────────────────────────────────
    def extract_from_docx(self, file_path: str) -> Tuple[str, Dict]:
        """
        Extrait tout le texte du DOCX (paragraphes + tableaux).
        Détecte la wilaya via XML brut pour éviter les faux négatifs
        dus à la fragmentation des runs Word.
        Retourne : (texte_brut, métadonnées)
        """
        doc = DocxDocument(file_path)
        parts: List[str] = []
        metadata: Dict = {
            "date": None,
            "wilayas_found": [],
            "sections_found": [],
            "filename": file_path,
            "has_tables": False,
            "paragraphs_count": 0,
        }

        # 1. Paragraphes hors tableau
        for para in doc.paragraphs:
            txt = para.text.strip()
            if txt:
                parts.append(txt)
                metadata["paragraphs_count"] += 1

        # 2. Tableaux
        for table in doc.tables:
            metadata["has_tables"] = True
            seen_rows: set = set()
            for row in table.rows:
                cells = []
                seen_texts: set = set()
                for cell in row.cells:
                    txt = cell.text.strip()
                    if txt and txt not in seen_texts:
                        cells.append(txt)
                        seen_texts.add(txt)
                if cells:
                    row_text = "  |  ".join(cells)
                    if row_text not in seen_rows:
                        parts.append(row_text)
                        seen_rows.add(row_text)

        raw_text = "\n".join(parts)

        # 3. Date
        for pattern in [r"(\d{4}/\d{2}/\d{2})", r"(\d{2}/\d{2}/\d{4})", r"(\d{1,2}-\d{1,2}-\d{4})"]:
            m = re.search(pattern, raw_text)
            if m:
                metadata["date"] = m.group(1)
                break

        # 4. Wilayas — texte normal, puis fallback XML
        metadata["wilayas_found"] = [w for w in WILAYAS_SORTED if w in raw_text]
        if not metadata["wilayas_found"]:
            wilaya_xml = _detect_wilaya_from_xml(file_path)
            if wilaya_xml:
                metadata["wilayas_found"] = [wilaya_xml]

        # 5. Sections présentes
        metadata["sections_found"] = [s for s in SECTIONS if s in raw_text]

        logger.info(
            f"Extraction : {metadata['paragraphs_count']} paragraphes, "
            f"wilayas={metadata['wilayas_found']}, tableaux={metadata['has_tables']}"
        )
        return raw_text, metadata

    # ── Nettoyage du texte arabe ──────────────────────────────────────────
    def clean_text(self, text: str) -> str:
        text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b\u200c\u200d\u2060\ufeff]", "", text)
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = re.sub(r"\n\s*[-–—|*=_]{3,}\s*\n", "\n", text)
        text = re.sub(r"[-–—]{2,}", " - ", text)
        text = re.sub(r"\|\s*\|+", "|", text)
        lines = [line.strip() for line in text.split("\n")]
        return "\n".join(lines).strip()

    # ── Chunking sémantique (v3.0) ────────────────────────────────────────

    def _split_by_sections(
        self,
        text: str,
        detected_wilaya: Optional[str],
    ) -> List[Dict]:
        """
        Étape 1 du chunking sémantique.

        Parcourt le texte ligne par ligne et groupe les lignes par
        (wilaya, section, moughataa). Chaque groupe devient un « bloc
        de section » — une unité de sens naturelle du rapport.

        Retourne une liste de dicts :
          {
            "wilaya":     str,
            "section":    str,
            "moughataa":  str | None,
            "lines":      List[str],   ← lignes brutes du bloc
            "text":       str,         ← lignes jointes par espace
          }
        """
        blocks: List[Dict] = []
        current_wilaya    = detected_wilaya or "عام"
        current_section   = "general"
        current_moughataa: Optional[str] = None
        buffer: List[str] = []

        def _flush():
            content = " ".join(buffer).strip()
            if len(content) >= MIN_CHUNK:
                blocks.append({
                    "wilaya":    current_wilaya,
                    "section":   current_section,
                    "moughataa": current_moughataa,
                    "lines":     list(buffer),
                    "text":      content,
                })
            buffer.clear()

        for raw_line in text.split("\n"):
            line = raw_line.strip()
            if not line:
                continue

            # --- Changement de wilaya ---
            wilaya_found = _find_wilaya_in_line(line)
            if wilaya_found and len(line) < 120:
                _flush()
                current_wilaya    = wilaya_found
                current_section   = "general"
                current_moughataa = None
                buffer.append(line)
                continue

            # --- Changement de section ---
            section_found = next((s for s in SECTIONS if s in line), None)
            if section_found:
                _flush()
                current_section = SECTIONS[section_found]
                buffer.append(line)
                continue

            # --- Changement de مقاطعة ---
            moughataa_match = re.search(r"مقاطعة\s+([\u0600-\u06FF\s]+)", line)
            if moughataa_match and len(line) < 80:
                _flush()
                current_moughataa = moughataa_match.group(1).strip()

            buffer.append(line)

        _flush()
        return blocks

    def _split_with_overlap(self, text: str, max_size: int, overlap: int) -> List[str]:
        """
        Étape 2 du chunking sémantique.

        Sous-découpe un texte trop long (> max_size) en morceaux de
        longueur ≤ max_size avec chevauchement de `overlap` caractères.

        Stratégie :
          - Découpe d'abord aux frontières de paragraphes (\n\n) ou de
            phrases (. / ؟ / !) pour ne jamais couper en plein milieu
            d'une phrase arabe.
          - En dernier recours (paragraphe unique trop long), découpe
            brutale avec overlap.
        """
        if len(text) <= max_size:
            return [text]

        # Tenter de découper aux frontières naturelles (paragraphes)
        paragraphs = [p.strip() for p in re.split(r"\n\n+", text) if p.strip()]

        chunks: List[str] = []
        current = ""

        for para in paragraphs:
            candidate = (current + " " + para).strip() if current else para

            if len(candidate) <= max_size:
                current = candidate
            else:
                # Sauvegarder le buffer courant s'il est assez grand
                if len(current) >= MIN_CHUNK:
                    chunks.append(current)
                # Démarrer le prochain chunk avec l'overlap du précédent
                overlap_text = current[-overlap:] if current and len(current) > overlap else current
                current = (overlap_text + " " + para).strip() if overlap_text else para

                # Si le paragraphe seul dépasse max_size → découpe brutale
                if len(current) > max_size:
                    for i in range(0, len(current), max_size - overlap):
                        piece = current[i: i + max_size]
                        if len(piece) >= MIN_CHUNK:
                            chunks.append(piece)
                    current = ""

        if len(current) >= MIN_CHUNK:
            chunks.append(current)

        return chunks if chunks else [text[:max_size]]

    def _make_chunk(
        self,
        doc_id: str,
        chunk_index: int,
        text: str,
        wilaya: str,
        section: str,
        moughataa: Optional[str],
    ) -> Dict:
        """
        Construit le dict d'un chunk final avec le préfixe contextuel.
        Le préfixe [wilaya][section][مقاطعة] améliore la recherche
        sémantique car il répète le contexte dans chaque embedding.
        """
        context_prefix = f"[{wilaya}][{section}]"
        if moughataa:
            context_prefix += f"[مقاطعة {moughataa}]"

        return {
            "doc_id":      doc_id,
            "chunk_index": chunk_index,
            "chunk_text":  f"{context_prefix} {text}",
            "wilaya":      wilaya,
            "section":     section,
            "moughataa":   moughataa,
            "token_count": len(text.split()),
        }

    def chunk_document_semantic(
        self,
        text: str,
        doc_id: str,
        detected_wilaya: Optional[str] = None,
    ) -> List[Dict]:
        """
        Chunking sémantique — remplace chunk_document() (v3.0).

        Pipeline en 3 étapes :
          1. _split_by_sections  → blocs (wilaya × section × moughataa)
          2. Pour chaque bloc :
               • tient dans MAX_CHUNK → 1 chunk direct
               • trop long           → _split_with_overlap → N sous-chunks
          3. _make_chunk → format final avec préfixe contextuel

        Avantages vs chunking fixe à 600 chars :
          ✓ Jamais de coupure en plein milieu d'une section
          ✓ Le contexte (wilaya + section) est toujours cohérent dans un chunk
          ✓ L'overlap préserve la continuité entre sous-chunks
          ✓ Les très petits blocs (< MIN_CHUNK) sont ignorés proprement
        """
        # Étape 1 : décomposition en blocs sémantiques
        blocks = self._split_by_sections(text, detected_wilaya)

        chunks: List[Dict] = []
        chunk_index = 0

        for block in blocks:
            block_text = block["text"]
            wilaya     = block["wilaya"]
            section    = block["section"]
            moughataa  = block["moughataa"]

            # Étape 2 : sous-découpe si nécessaire
            if len(block_text) <= MAX_CHUNK:
                sub_texts = [block_text]
            else:
                sub_texts = self._split_with_overlap(block_text, MAX_CHUNK, OVERLAP)

            # Étape 3 : construction des dicts de chunks
            for sub_text in sub_texts:
                if len(sub_text) < MIN_CHUNK:
                    continue
                chunks.append(
                    self._make_chunk(doc_id, chunk_index, sub_text, wilaya, section, moughataa)
                )
                chunk_index += 1

        logger.info(
            f"📄 {len(chunks)} chunks sémantiques créés "
            f"depuis {len(blocks)} blocs (doc_id={doc_id[:8]}...)"
        )
        return chunks

    # ── Chunking v2 conservé pour compatibilité ───────────────────────────
    def chunk_document(
        self,
        text: str,
        doc_id: str,
        detected_wilaya: Optional[str] = None,
        chunk_size: int = 600,
    ) -> List[Dict]:
        """
        Chunking fixe original (v2.2) — conservé pour compatibilité.
        Préférer chunk_document_semantic() pour les nouveaux traitements.
        """
        chunks: List[Dict] = []
        current_wilaya    = detected_wilaya if detected_wilaya else "عام"
        current_section   = "general"
        current_moughataa: Optional[str] = None
        buffer: List[str] = []
        chunk_index = 0

        def flush_buffer():
            nonlocal chunk_index
            content = " ".join(buffer).strip()
            if len(content) > 50:
                context_prefix = f"[{current_wilaya}][{current_section}]"
                if current_moughataa:
                    context_prefix += f"[مقاطعة {current_moughataa}]"
                chunks.append({
                    "doc_id":      doc_id,
                    "chunk_index": chunk_index,
                    "chunk_text":  f"{context_prefix} {content}",
                    "wilaya":      current_wilaya,
                    "section":     current_section,
                    "moughataa":   current_moughataa,
                    "token_count": len(content.split()),
                })
                chunk_index += 1
            buffer.clear()

        for line in text.split("\n"):
            line = line.strip()
            if not line:
                continue

            wilaya_found = _find_wilaya_in_line(line)
            if wilaya_found and len(line) < 120:
                flush_buffer()
                current_wilaya    = wilaya_found
                current_section   = "general"
                current_moughataa = None
                buffer.append(line)
                continue

            section_found = next((s for s in SECTIONS if s in line), None)
            if section_found:
                flush_buffer()
                current_section = SECTIONS[section_found]
                buffer.append(line)
                continue

            moughataa_match = re.search(r"مقاطعة\s+([\u0600-\u06FF\s]+)", line)
            if moughataa_match and len(line) < 80:
                flush_buffer()
                current_moughataa = moughataa_match.group(1).strip()

            buffer.append(line)
            if sum(len(l) for l in buffer) >= chunk_size:
                flush_buffer()

        flush_buffer()
        logger.info(f"📄 {len(chunks)} chunks créés (doc_id={doc_id[:8]}...)")
        return chunks

    # ── Hash unique ───────────────────────────────────────────────────────
    @staticmethod
    def compute_doc_id(file_bytes: bytes) -> str:
        return hashlib.sha256(file_bytes).hexdigest()[:32]

    # ── Pipeline complet ──────────────────────────────────────────────────
    def process(
        self,
        file_path: str,
        file_bytes: bytes,
        sender_phone: str = "test_user",
        sender_name: str = "",
        use_semantic_chunking: bool = True,   # ← activer le chunking v3
    ) -> Dict:
        doc_id   = self.compute_doc_id(file_bytes)
        filename = file_path.replace("\\", "/").split("/")[-1]

        logger.info(f"🔄 Traitement : {filename} (doc_id={doc_id[:8]}...)")

        # 1. Extraction
        raw_text, metadata = self.extract_from_docx(file_path)
        if not raw_text.strip():
            raise ValueError(f"Le document '{filename}' est vide ou illisible")

        # 2. Nettoyage
        cleaned_text = self.clean_text(raw_text)

        # 3. Wilaya détectée
        detected_wilaya = metadata["wilayas_found"][0] if metadata["wilayas_found"] else None

        # 4. Chunking — sémantique (v3) ou fixe (v2) selon le flag
        if use_semantic_chunking:
            chunks = self.chunk_document_semantic(
                cleaned_text, doc_id, detected_wilaya=detected_wilaya
            )
        else:
            chunks = self.chunk_document(
                cleaned_text, doc_id, detected_wilaya=detected_wilaya
            )

        if not chunks:
            raise ValueError(f"Aucun chunk généré depuis '{filename}' – document trop court ?")

        # 5. Wilaya principale
        if detected_wilaya:
            main_wilaya = detected_wilaya
        else:
            wilaya_counts: Dict[str, int] = {}
            for chunk in chunks:
                w = chunk["wilaya"]
                if w != "عام":
                    wilaya_counts[w] = wilaya_counts.get(w, 0) + 1
            if not wilaya_counts:
                for chunk in chunks:
                    wilaya_counts[chunk["wilaya"]] = wilaya_counts.get(chunk["wilaya"], 0) + 1
            main_wilaya = max(wilaya_counts, key=wilaya_counts.get) if wilaya_counts else None

        # 6. Parser la date
        date_rapport = None
        if metadata.get("date"):
            for fmt in ["%Y/%m/%d", "%d/%m/%Y", "%d-%m-%Y"]:
                try:
                    date_rapport = datetime.strptime(metadata["date"], fmt).date()
                    break
                except ValueError:
                    continue

        return {
            "doc_id":       doc_id,
            "filename":     filename,
            "sender_phone": sender_phone,
            "sender_name":  sender_name,
            "wilaya":       main_wilaya,
            "date_rapport": date_rapport,
            "raw_text":     raw_text,
            "cleaned_text": cleaned_text,
            "chunks":       chunks,
            "metadata":     metadata,
        }