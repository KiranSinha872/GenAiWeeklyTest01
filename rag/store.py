"""Shared settings for ingestion and question answering."""
from functools import lru_cache
from pathlib import Path

import chromadb
from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

ROOT = Path(__file__).resolve().parents[1]
PDF = ROOT / "data" / "arthashastra_and_gita_compendium_50p.pdf"
PDF_SHA256 = "4375528c04adb94d7a7c8e8f4538303f7438340b176a5b7de6a6b474809741f9"
DB = ROOT / "db"
COLLECTION = "compendium-minilm-v2-" + PDF_SHA256[:12]


@lru_cache(maxsize=1)
def encoder():
    model = ONNXMiniLM_L6_V2()
    model.DOWNLOAD_PATH = DB / "model-cache"
    return model


@lru_cache(maxsize=1)
def client():
    return chromadb.PersistentClient(path=str(DB / "chroma"))


def ready_collection():
    from chromadb.errors import NotFoundError

    try:
        collection = client().get_collection(COLLECTION, embedding_function=None)
    except NotFoundError as exc:
        raise RuntimeError("Build the index first with python -m rag.ingest") from exc
    expected = (collection.metadata or {}).get("chunk_count")
    if not expected or collection.count() != expected:
        raise RuntimeError("Index is incomplete. Run python -m rag.ingest to resume.")
    return collection
