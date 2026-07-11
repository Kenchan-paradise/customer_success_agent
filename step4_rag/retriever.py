import os
import chromadb
from chromadb.utils import embedding_functions

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DB_DIR = os.path.join(SCRIPT_DIR, "chroma_db")

_client = chromadb.PersistentClient(path = DB_DIR)
_embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name = "all-MiniLM-L6-v2"
)
_collection = _client.get_collection("business_docs", embedding_function = _embedding_fn)

def retrieve_context(question, n_results = 3):
    """Return the top_n most relevant chunks as a single formatted string."""
    results = _collection.query(query_texts = [question], n_results = n_results)
    chunks = results["documents"][0]
    sources = [meta["source"] for meta in results["metadatas"][0]]

    formatted ="\n\n".join(
        f"[From {src}]\n{chunk}" for src, chunk in zip(sources, chunks)
    )
    return formatted