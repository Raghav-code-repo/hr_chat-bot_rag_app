import os
import json
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

DATA_PATH = os.path.join(os.path.dirname(__file__), "../data/policies/hrhelpboard_policies.txt")
INDEX_PATH = os.path.join(os.path.dirname(__file__), "../data/index/faiss_index.faiss")
META_PATH  = os.path.join(os.path.dirname(__file__), "../data/index/chunks_meta.json")

MODEL_NAME = "all-MiniLM-L6-v2"

def load_text():
    with open(DATA_PATH, encoding="utf-8") as f:
        return f.read()

def chunk_text(text, chunk_size=400):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size):
        chunk = " ".join(words[i:i+chunk_size])
        chunks.append(chunk)
    return chunks

def build_index():
    text = load_text()
    chunks = chunk_text(text)
    embed_model = SentenceTransformer(MODEL_NAME)
    embeddings = embed_model.encode(chunks, convert_to_numpy=True)

    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)

    os.makedirs(os.path.dirname(INDEX_PATH), exist_ok=True)
    faiss.write_index(index, INDEX_PATH)

    meta = [{"text": chunks[i], "id": i} for i in range(len(chunks))]
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f)

    print("Index built:", len(chunks), "chunks")

if __name__ == "__main__":
    build_index()
