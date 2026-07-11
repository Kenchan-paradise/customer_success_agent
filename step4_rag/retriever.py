import os
import chromadb
from chromadb.utils import embedding_functions

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DB_DIR = os.path.join(SCRIPT_DIR, "chroma_db")

_client = chromadb.PersistentClient(path = DB_DIR)
_embedding_fn = embedding_functions.SenteneTransformerEmbeddingFunction(
    model_name = "all-MiniLM-L6-v2"
)
_collection = _client.get_collection("business_docs", embedding_function = _embedding_fn)

def retrieve_context(question, n_results = 3):
