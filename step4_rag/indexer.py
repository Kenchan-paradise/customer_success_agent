import os
import chromadb
from chromadb.utils import embedding_functions


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DOCS_DIR = os.path.join(SCRIPT_DIR, "docs")
DB_DIR = os.path.join(SCRIPT_DIR, "chroma_db")

def chunk_text(text, chunk_size = 500, overlap = 50):
    """Split text into overlapping chunks by character count."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap # step back so context isn't cut mid-thought
    return chunks

def main():
    client = chromadb.PersistentClient(path = DB_DIR)

    embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name = "all-MiniLM_L6_v2"
    )

    # Wipe and recreate collection each run - simplest way to handle doc updates
    try:
        client.delete_collection("business_docs")
    except Exception:
        pass
    collection = client.create_collection(
        name = "business_docs", embedding_function = embedding_fn
    )

    ids, documents, metadatas = [], [], []
    for filename in os.listdir(DOCS_DIR):
        if not filename.endswith(".md"):
            continue
        filepath = os.path.join(DOCS_DIR, filename)
        with open(filepath, "r", encoding = "utf-8") as f:
            text = f.read()
        
        for i, chunk in enumerate(chunk_text(text)):
            ids.append(f"{filename}-{i}")
            documents.append(chunk)
            metadatas.append({"source": filename})

    collection.add(ids = ids, documents = documents, metadatas = metadatas)
    print(f"Indexed {len(ids)} chunks from {len(os.listdir(DOCS_DIR))} files into {DB_DIR}")

if __name__ == "__main__":
    main()