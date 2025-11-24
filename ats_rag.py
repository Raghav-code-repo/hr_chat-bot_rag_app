import streamlit as st
import os
import io
from typing import List, Dict
from functools import lru_cache

# -------- PDF/DOCX extraction --------
import pdfplumber
import docx

# Embeddings + vector search
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss

# Local Ollama
import requests
import json


# ============================================================
# CONFIG
# ============================================================
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
OLLAMA_HOST = "http://127.0.0.1:11434"
OLLAMA_MODEL = "llama3.2:3b"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100


# ============================================================
# TEXT EXTRACTION
# ============================================================
def extract_text(file) -> str:
    filename = file.name.lower()

    # PDF
    if filename.endswith(".pdf"):
        try:
            with pdfplumber.open(file) as pdf:
                return "\n".join(
                    [page.extract_text() or "" for page in pdf.pages]
                )
        except Exception as e:
            return f"[PDF parse error] {e}"

    # DOCX
    elif filename.endswith(".docx"):
        try:
            doc = docx.Document(file)
            return "\n".join([p.text for p in doc.paragraphs])
        except Exception as e:
            return f"[DOCX parse error] {e}"

    # TXT
    elif filename.endswith(".txt"):
        try:
            return file.read().decode("utf-8", errors="ignore")
        except:
            return file.read().decode(errors="ignore")

    return ""


# ============================================================
# CHUNKING
# ============================================================
def naive_text_split(text: str, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP):
    if not text:
        return []

    words = text.split()
    chunks = []
    i = 0

    while i < len(words):
        part = words[i:i + chunk_size]
        chunks.append(" ".join(part))
        i += chunk_size - chunk_overlap

    return chunks


# ============================================================
# EMBEDDINGS + FAISS
# ============================================================
@lru_cache(maxsize=1)
def get_embedder():
    return SentenceTransformer(EMBED_MODEL_NAME)


def build_faiss_index(chunks: List[str]):
    embedder = get_embedder()
    vectors = embedder.encode(chunks, convert_to_numpy=True)

    # Normalize
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1
    vectors = vectors / norms

    dim = vectors.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(vectors)

    return index, vectors


def query_faiss(index, vector_matrix, chunks: List[str], query: str, top_k=5):
    embedder = get_embedder()
    q = embedder.encode([query], convert_to_numpy=True)
    q = q / (np.linalg.norm(q) + 1e-12)

    D, I = index.search(q, top_k)

    output = []
    for score, idx in zip(D[0], I[0]):
        output.append((float(score), chunks[idx]))

    return output


# ============================================================
# HEURISTIC SCORING (NO LLM)
# ============================================================
def heuristic_score(jd: str, resume_text: str, top_k=5) -> Dict:
    chunks = naive_text_split(resume_text)
    if not chunks:
        return {"score": 0, "details": "No text found.", "excerpts": []}

    index, vecs = build_faiss_index(chunks)
    results = query_faiss(index, vecs, chunks, jd, top_k)

    sims = [max(0.0, min(1.0, s)) for s, _ in results]
    score = int(np.mean(sims) * 100)

    return {
        "score": score,
        "details": f"Mean similarity {np.mean(sims):.3f}",
        "excerpts": [c for _, c in results]
    }


# ============================================================
# OLLAMA LLM SCORING (LOCAL)
# ============================================================
def ollama_api_score(jd: str, resume_text: str, top_k=5) -> Dict:
    chunks = naive_text_split(resume_text)
    if not chunks:
        return {"score": 0, "excerpts": [], "details": "Resume empty."}

    index, vecs = build_faiss_index(chunks)
    results = query_faiss(index, vecs, chunks, jd, top_k)

    context = "\n---\n".join([r[1] for r in results])

    prompt = f"""
You are an ATS resume scoring expert.

Job Description:
{jd}

Relevant Resume Extracts:
{context}

Return valid JSON in this format only:

{{
  "score": <integer 0-100>,
  "strengths": ["...", "...", "..."],
  "weaknesses": ["...", "...", "..."],
  "recommendation": "two-line recommendation"
}}
"""

    try:
        response = requests.post(
            f"{OLLAMA_HOST}/api/chat",
            json={
                "model": OLLAMA_MODEL,
                "messages": [
                    {"role": "user", "content": prompt}
                ],
                "stream": False
            },
            timeout=120
        )
        response.raise_for_status()

        data = response.json()
        text = data.get("message", {}).get("content", "")

        # Extract JSON
        start = text.find("{")
        end = text.rfind("}")

        if start != -1 and end != -1:
            parsed = json.loads(text[start:end + 1])
            return {
                "score": int(parsed.get("score", 0)),
                "excerpts": [r[1] for r in results],
                "details": parsed
            }

        return {"score": 0, "details": text, "excerpts": []}

    except Exception as e:
        return {"score": 0, "details": str(e), "excerpts": []}


# ============================================================
# STREAMLIT UI
# ============================================================
st.set_page_config(page_title="Local RAG ATS Screener", layout="wide")
st.title("📄 Local RAG ATS Screening (FAISS + LLaMA + Embeddings)")

with st.sidebar:
    st.header("Settings")
    method = st.radio(
        "Scoring method",
        ["Embedding heuristic (fast, no LLM)", "Local LLaMA (better scoring)"],
    )
    top_k = st.slider("Relevant resume chunks to use", 1, 10, 5)

col_left, col_right = st.columns([1, 2])

with col_left:
    jd_file = st.file_uploader("Job Description (optional)", type=["pdf", "docx", "txt"])
    jd_manual = st.text_area("Or paste Job Description", height=200)

    resumes = st.file_uploader(
        "Upload Resumes",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True
    )
    run_btn = st.button("Run ATS scoring")


with col_right:
    st.subheader("Results")
    output_panel = st.empty()


# ============================================================
# MAIN
# ============================================================
if run_btn:

    # JD Load
    if jd_file:
        jd = extract_text(jd_file)
    else:
        jd = jd_manual

    if not jd.strip():
        st.error("Please provide a Job Description.")
    elif not resumes:
        st.error("Please upload at least one resume.")
    else:
        results = []

        for res in resumes:
            text = extract_text(res)
            name = res.name

            if not text.strip():
                results.append({"name": name, "score": 0, "details": "Empty resume."})
                continue

            if method.startswith("Embedding"):
                out = heuristic_score(jd, text, top_k)
            else:
                out = ollama_api_score(jd, text, top_k)

            results.append({"name": name, "score": out["score"], "details": out})

        # Sort by ranking
        results = sorted(results, key=lambda x: x["score"], reverse=True)

        import pandas as pd
        df = pd.DataFrame(
            [{"Resume": r["name"], "Score": r["score"]} for r in results]
        )
        output_panel.dataframe(df)

        # Detailed view
        for r in results:
            with st.expander(f"{r['name']} — Score: {r['score']}"):
                details = r["details"]
                st.write(details)

        st.success("Scoring complete!")

st.markdown("---")
st.info("Runs fully offline using FAISS, SentenceTransformer, and Ollama LLaMA.")
