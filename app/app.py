import streamlit as st
import requests
import json
import os
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

#from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings

from langchain_community.vectorstores import FAISS

# ------------------------------
# Paths
# ------------------------------
BASE_DIR = os.path.dirname(__file__)
INDEX_PATH = os.path.join(BASE_DIR, "../data/index/faiss_index.faiss")
META_PATH  = os.path.join(BASE_DIR, "../data/index/chunks_meta.json")

# ------------------------------
# Load Embedding Model & Index
# ------------------------------
# ============================================
# 1️⃣ Force offline mode (optional but safe)
# ============================================
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

# ============================================
# 2️⃣ Load embedding model from local folder
# ============================================
local_model_path = r"D:/models/all-MiniLM-L6-v2"  #D:\models\all-MiniLM-L6-v2

embeddings = HuggingFaceEmbeddings(
    model_name=local_model_path
)
@st.cache_resource
def load_index():
    #embed_model = SentenceTransformer("all-MiniLM-L6-v2")
    embed_model= embeddings
    index = faiss.read_index(INDEX_PATH)
    with open(META_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)
    return embed_model, index, meta

embed_model, index, meta = load_index()


# ------------------------------
# Retrieve Relevant Chunks (RAG)
# ------------------------------
def retrieve_context(question, top_k=3):
    # Generate embedding for the query using HuggingFaceEmbeddings
    q_emb = np.array([embed_model.embed_query(question)], dtype="float32")

    # Search FAISS index
    D, I = index.search(q_emb, top_k)

    # Return matched text chunks
    return "\n\n".join([meta[i]["text"] for i in I[0]])

# ------------------------------
# Build conversation context
# ------------------------------
def build_message_history():
    history = ""
    for msg in st.session_state.messages[-6:]:
        role = "User" if msg["role"] == "user" else "Assistant"
        history += f"{role}: {msg['content']}\n"
    return history


# ------------------------------
# Streamlit Setup
# ------------------------------
st.set_page_config(page_title="HR Policy Chatbot", layout="wide")
st.title("💼 HR Policy Chatbot")

if "messages" not in st.session_state:
    st.session_state.messages = []


# ------------------------------
# Display conversation history
# ------------------------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])


# ------------------------------
# User Input
# ------------------------------
prompt = st.chat_input("Ask something about HR policies...")

if prompt:

    # 1️⃣ Display user message immediately
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # 2️⃣ Show "Thinking..." first
    with st.chat_message("assistant"):
        placeholder = st.empty()
        placeholder.markdown("🤔 Thinking...")

        full_response = ""

        # Retrieve policy chunks
        context = retrieve_context(prompt, top_k=3)

        # Build augmented prompt
        conv_history = build_message_history()
        augmented_prompt = f"""
You are an HR policy expert. Use the retrieved HR policy context and conversation history to answer.

Conversation History:
{conv_history}

Retrieved Policy Context:
{context}

User Question:
{prompt}

Answer professionally and accurately.
"""

        payload = {
            "model": "llama3.2:3b",
            "prompt": augmented_prompt,
            "stream": True
        }

        # 3️⃣ Stream response from Ollama
        with requests.post(
            "http://localhost:11434/api/generate",
            json=payload,
            stream=True,
        ) as r:
            for line in r.iter_lines():
                if line:
                    data = json.loads(line)
                    token = data.get("response", "")
                    full_response += token
                    placeholder.markdown(full_response)

    # 4️⃣ Save assistant final answer
    st.session_state.messages.append(
        {"role": "assistant", "content": full_response}
    )
