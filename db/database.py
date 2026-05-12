"""
db/database.py - Gestion de la connexion PostgreSQL + pgvector
"""
import psycopg2
import psycopg2.pool
from psycopg2.extras import RealDictCursor
from pgvector.psycopg2 import register_vector
import logging
import os
from contextlib import contextmanager
from typing import Generator, Tuple

from config import settings

logger = logging.getLogger(__name__)

# Pool global de connexions (lazy initialization)
_pool: psycopg2.pool.ThreadedConnectionPool | None = None


def get_pool() -> psycopg2.pool.ThreadedConnectionPool:
    """Initialise et retourne le pool de connexions (singleton)"""
    global _pool
    if _pool is None:
        try:
            _pool = psycopg2.pool.ThreadedConnectionPool(
                minconn=2,
                maxconn=10,
                host=settings.DB_HOST,
                port=settings.DB_PORT,
                dbname=settings.DB_NAME,
                user=settings.DB_USER,
                password=settings.DB_PASSWORD,
                connect_timeout=10,
            )
            logger.info(f" Pool PostgreSQL créé ({settings.DB_HOST}:{settings.DB_PORT}/{settings.DB_NAME})")
        except psycopg2.OperationalError as e:
            logger.error(f" Impossible de créer le pool PostgreSQL: {e}")
            raise
    return _pool


def get_connection() -> psycopg2.extensions.connection:
    """Obtenir une connexion du pool avec pgvector activé"""
    conn = get_pool().getconn()
    register_vector(conn)
    return conn


def release_connection(conn: psycopg2.extensions.connection) -> None:
    """Remettre la connexion dans le pool"""
    if conn:
        get_pool().putconn(conn)


@contextmanager
def db_context() -> Generator[Tuple, None, None]:
    """
    Context manager pour utilisation avec 'with':

        with db_context() as (cur, conn):
            cur.execute("SELECT ...")
            result = cur.fetchall()
        # commit automatique, connexion retournée au pool

    En cas d'exception: rollback automatique + log
    """
    conn = None
    cur = None
    try:
        conn = get_connection()
        cur = conn.cursor(cursor_factory=RealDictCursor)
        yield cur, conn
        conn.commit()
    except Exception as e:
        if conn:
            conn.rollback()
        logger.error(f"❌ Transaction annulée: {type(e).__name__}: {e}")
        raise
    finally:
        if cur:
            cur.close()
        if conn:
            release_connection(conn)


def init_database() -> None:
    """
    Initialiser la base de données:
    - Créer les extensions (vector, uuid-ossp)
    - Créer toutes les tables, index, fonctions
    """
    schema_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "schema.sql")

    if not os.path.exists(schema_path):
        raise FileNotFoundError(f"Schema SQL introuvable: {schema_path}")

    with open(schema_path, "r", encoding="utf-8") as f:
        schema_sql = f.read()

    with db_context() as (cur, conn):
        cur.execute(schema_sql)

    logger.info(" Base de données initialisée avec succès")


def test_connection() -> dict:
    """
    Tester la connexion et retourner les infos de la base.
    Utilisé par le endpoint /health
    """
    try:
        with db_context() as (cur, conn):
            cur.execute("SELECT version(), current_database(), pg_database_size(current_database()) AS db_size")
            row = dict(cur.fetchone())

            # Vérifier pgvector
            cur.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
            vec = cur.fetchone()
            vector_version = dict(vec)["extversion"] if vec else "non installé"

            # Compter les documents et chunks
            cur.execute("SELECT COUNT(*) AS cnt FROM documents")
            doc_count = dict(cur.fetchone())["cnt"]

            cur.execute("SELECT COUNT(*) AS cnt FROM document_chunks")
            chunk_count = dict(cur.fetchone())["cnt"]

        return {
            "status": "ok",
            "database": row["current_database"],
            "postgres_version": row["version"].split(" ")[1],
            "pgvector_version": vector_version,
            "db_size_bytes": row["db_size"],
            "documents_count": doc_count,
            "chunks_count": chunk_count,
        }
    except Exception as e:
        logger.error(f" Connexion DB échouée: {e}")
        return {"status": "error", "message": str(e)}


def close_pool() -> None:
    """Fermer proprement le pool (à l'arrêt de l'app)"""
    global _pool
    if _pool:
        _pool.closeall()
        _pool = None
        logger.info("Pool PostgreSQL fermé")


DBContext = db_context
