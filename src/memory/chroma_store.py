import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

from src.config import settings

_client: chromadb.PersistentClient | None = None
_collection = None


def get_collection():
    global _client, _collection
    if _client is None:
        _client = chromadb.PersistentClient(path=settings.chroma_persist_path)
        ef = SentenceTransformerEmbeddingFunction(model_name=settings.embedding_model)
        _collection = _client.get_or_create_collection(
            "maestro_memory",
            embedding_function=ef,
        )
    return _collection
