-- =============================================
-- SCHEMA SQL – SYSTÈME RAG MINISTÈRE INTÉRIEUR
-- PostgreSQL + pgvector
-- Version 3.0 — BGE-M3 (1024D) + FTS arabe
-- =============================================
-- À utiliser pour :
--   • Une nouvelle installation (DROP + recréation)
--   • OU une migration depuis v2.0 (voir section MIGRATION en bas)
-- =============================================

-- 1. Extensions obligatoires
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- 2. Table des documents reçus des walis
CREATE TABLE IF NOT EXISTS documents (
    id              SERIAL PRIMARY KEY,
    doc_id          VARCHAR(64) UNIQUE NOT NULL,
    filename        VARCHAR(255) NOT NULL,
    sender_phone    VARCHAR(30),
    sender_name     VARCHAR(100),
    wilaya          VARCHAR(100),
    date_rapport    DATE,
    raw_text        TEXT,
    cleaned_text    TEXT,
    total_chunks    INTEGER DEFAULT 0,
    status          VARCHAR(20) DEFAULT 'processed',
    error_message   TEXT,
    created_at      TIMESTAMP DEFAULT NOW(),
    updated_at      TIMESTAMP DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_documents_wilaya  ON documents (wilaya);
CREATE INDEX IF NOT EXISTS idx_documents_date    ON documents (date_rapport DESC);
CREATE INDEX IF NOT EXISTS idx_documents_sender  ON documents (sender_phone);

-- 3. Table des chunks vectorisés — vector(1024) pour BGE-M3
CREATE TABLE IF NOT EXISTS document_chunks (
    id              SERIAL PRIMARY KEY,
    chunk_id        UUID DEFAULT uuid_generate_v4() UNIQUE,
    doc_id          VARCHAR(64) REFERENCES documents(doc_id) ON DELETE CASCADE,
    chunk_index     INTEGER NOT NULL,
    chunk_text      TEXT NOT NULL,
    wilaya          VARCHAR(100),
    section         VARCHAR(50),
    moughataa       VARCHAR(100),
    embedding       vector(1024),              -- BGE-M3 (1024D)
    fts_vector      tsvector,                  -- recherche plein texte arabe
    token_count     INTEGER,
    created_at      TIMESTAMP DEFAULT NOW()
);

-- Index HNSW (cosine) pour la recherche vectorielle
CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
    ON document_chunks
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 128);

-- Index GIN pour la recherche plein texte (BM25)
CREATE INDEX IF NOT EXISTS idx_chunks_fts
    ON document_chunks USING GIN (fts_vector);

-- Index classiques pour filtrage
CREATE INDEX IF NOT EXISTS idx_chunks_doc_id   ON document_chunks (doc_id);
CREATE INDEX IF NOT EXISTS idx_chunks_wilaya   ON document_chunks (wilaya);
CREATE INDEX IF NOT EXISTS idx_chunks_section  ON document_chunks (section);

-- 4. Table des sessions de chat
CREATE TABLE IF NOT EXISTS chat_sessions (
    id                SERIAL PRIMARY KEY,
    message_id        UUID DEFAULT uuid_generate_v4() UNIQUE,
    session_id        VARCHAR(64) NOT NULL,
    user_identifier   VARCHAR(64) NOT NULL,
    role              VARCHAR(15) NOT NULL CHECK (role IN ('user', 'assistant')),
    content           TEXT NOT NULL,
    doc_id            VARCHAR(64),
    chunks_used       UUID[],
    similarity_scores FLOAT[],
    created_at        TIMESTAMP DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_sessions_user_date  ON chat_sessions (user_identifier, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_sessions_session_id ON chat_sessions (session_id);

-- 5. Table des utilisateurs autorisés
CREATE TABLE IF NOT EXISTS authorized_users (
    id           SERIAL PRIMARY KEY,
    phone_number VARCHAR(30) UNIQUE NOT NULL,
    display_name VARCHAR(100),
    wilaya       VARCHAR(100),
    role         VARCHAR(20) DEFAULT 'wali' CHECK (role IN ('wali', 'admin', 'ministere', 'viewer')),
    can_upload   BOOLEAN DEFAULT TRUE,
    can_query    BOOLEAN DEFAULT TRUE,
    is_active    BOOLEAN DEFAULT TRUE,
    last_seen    TIMESTAMP,
    created_at   TIMESTAMP DEFAULT NOW()
);

-- 6. Table de logs des événements
CREATE TABLE IF NOT EXISTS event_logs (
    id              SERIAL PRIMARY KEY,
    event_type      VARCHAR(50) NOT NULL,
    user_identifier VARCHAR(64),
    doc_id          VARCHAR(64),
    details         JSONB DEFAULT '{}',
    ip_address      VARCHAR(45),
    created_at      TIMESTAMP DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_event_logs_type_date ON event_logs (event_type, created_at DESC);

-- 7. Vue enrichie chunks + document parent
CREATE OR REPLACE VIEW v_chunks_with_doc AS
SELECT
    dc.id, dc.chunk_id, dc.doc_id, dc.chunk_index,
    dc.chunk_text, dc.wilaya, dc.section, dc.moughataa, dc.token_count,
    d.date_rapport, d.filename, d.sender_phone, d.sender_name
FROM document_chunks dc
JOIN documents d ON dc.doc_id = d.doc_id;

-- 8. Fonction de recherche vectorielle — vector(1024)
CREATE OR REPLACE FUNCTION search_chunks(
    query_embedding vector(1024),
    top_k           INTEGER DEFAULT 5,
    filter_wilaya   VARCHAR DEFAULT NULL,
    filter_section  VARCHAR DEFAULT NULL,
    min_similarity  FLOAT DEFAULT 0.3
)
RETURNS TABLE (
    chunk_id     UUID,
    doc_id       VARCHAR,
    chunk_text   TEXT,
    wilaya       VARCHAR,
    section      VARCHAR,
    moughataa    VARCHAR,
    date_rapport DATE,
    filename     VARCHAR,
    similarity   FLOAT
)
LANGUAGE plpgsql AS $$
BEGIN
    RETURN QUERY
    SELECT
        dc.chunk_id, dc.doc_id, dc.chunk_text,
        dc.wilaya, dc.section, dc.moughataa,
        d.date_rapport, d.filename,
        1 - (dc.embedding <=> query_embedding) AS similarity
    FROM document_chunks dc
    JOIN documents d ON dc.doc_id = d.doc_id
    WHERE
        (filter_wilaya  IS NULL OR dc.wilaya  = filter_wilaya)
        AND (filter_section IS NULL OR dc.section = filter_section)
        AND (1 - (dc.embedding <=> query_embedding)) >= min_similarity
    ORDER BY dc.embedding <=> query_embedding
    LIMIT top_k;
END;
$$;

-- 9. Nettoyage des vieilles sessions
CREATE OR REPLACE FUNCTION cleanup_old_sessions(
    p_user_identifier VARCHAR,
    p_max_messages    INTEGER DEFAULT 50
)
RETURNS INTEGER LANGUAGE plpgsql AS $$
DECLARE deleted_count INTEGER;
BEGIN
    DELETE FROM chat_sessions
    WHERE user_identifier = p_user_identifier
      AND id NOT IN (
          SELECT id FROM chat_sessions
          WHERE user_identifier = p_user_identifier
          ORDER BY created_at DESC
          LIMIT p_max_messages
      );
    GET DIAGNOSTICS deleted_count = ROW_COUNT;
    RETURN deleted_count;
END;
$$;

SELECT 'Schema v3.0 (BGE-M3 1024D) prêt.' AS status;


-- =============================================
-- MIGRATION DEPUIS v2.0 (base déjà existante)
-- Exécuter UNIQUEMENT si la base existe déjà.
-- Commenter ce bloc pour une installation neuve.
-- =============================================
/*
BEGIN;

-- Supprimer l'ancien index HNSW 384D
DROP INDEX IF EXISTS idx_chunks_embedding_hnsw;

-- Vider les chunks (vecteurs 384D invalides avec BGE-M3)
TRUNCATE TABLE document_chunks RESTART IDENTITY CASCADE;

-- Migrer la colonne embedding
ALTER TABLE document_chunks ALTER COLUMN embedding TYPE vector(1024);

-- Ajouter la colonne fts_vector si absente
ALTER TABLE document_chunks ADD COLUMN IF NOT EXISTS fts_vector tsvector;

-- Recréer l'index HNSW 1024D
CREATE INDEX idx_chunks_embedding_hnsw
    ON document_chunks
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 128);

-- Créer l'index FTS si absent
CREATE INDEX IF NOT EXISTS idx_chunks_fts
    ON document_chunks USING GIN (fts_vector);

-- Recréer la fonction search_chunks en vector(1024)
CREATE OR REPLACE FUNCTION search_chunks(
    query_embedding vector(1024),
    top_k           INTEGER DEFAULT 5,
    filter_wilaya   VARCHAR DEFAULT NULL,
    filter_section  VARCHAR DEFAULT NULL,
    min_similarity  FLOAT DEFAULT 0.3
)
RETURNS TABLE (
    chunk_id UUID, doc_id VARCHAR, chunk_text TEXT,
    wilaya VARCHAR, section VARCHAR, moughataa VARCHAR,
    date_rapport DATE, filename VARCHAR, similarity FLOAT
)
LANGUAGE plpgsql AS $$
BEGIN
    RETURN QUERY
    SELECT dc.chunk_id, dc.doc_id, dc.chunk_text,
           dc.wilaya, dc.section, dc.moughataa,
           d.date_rapport, d.filename,
           1 - (dc.embedding <=> query_embedding) AS similarity
    FROM document_chunks dc
    JOIN documents d ON dc.doc_id = d.doc_id
    WHERE (filter_wilaya  IS NULL OR dc.wilaya  = filter_wilaya)
      AND (filter_section IS NULL OR dc.section = filter_section)
      AND (1 - (dc.embedding <=> query_embedding)) >= min_similarity
    ORDER BY dc.embedding <=> query_embedding
    LIMIT top_k;
END;
$$;

COMMIT;

SELECT 'Migration v2→v3 terminée. Réingérez tous vos documents.' AS statut;
*/