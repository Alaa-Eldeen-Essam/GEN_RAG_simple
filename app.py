import os
from io import BytesIO
from typing import List, Dict, Any, Optional
import base64

import numpy as np
import streamlit as st
import faiss
from groq import Groq
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer


# =========================================================
# 🔧 CONFIG
# =========================================================
st.set_page_config(
    page_title="RAG AI Assistant",
    page_icon="🤖",
    layout="wide",
)

GROQ_MODEL_NAME = "llama-3.3-70b-versatile"
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DATA_FOLDER = "data"

# 👉 Softer but still strict RAG prompt
BASE_SYSTEM_PROMPT = (
    "You are a Retrieval-Augmented Generation (RAG) assistant. "
    "You MUST base your answers ONLY on the information provided in the retrieved PDF context. "
    "You are allowed to summarize, paraphrase, and combine information from the context to answer the question.\n\n"
    "If the context clearly does not contain enough information to answer the question, "
    "respond with EXACTLY: \"I don't know\".\n\n"
    "You support both Arabic and English equally. "
    "If the user writes in Arabic, respond in Arabic. "
    "If the user writes in English, respond in English."
)

# Load API Key
GROQ_API_KEY = st.secrets.get("GROQ_API_KEY", "")
if not GROQ_API_KEY:
    st.error("🚨 Missing GROQ_API_KEY in secrets.")
    st.stop()

groq_client = Groq(api_key=GROQ_API_KEY)


# =========================================================
# 🎨 DARK THEME CSS (ONLY dark mode)
# =========================================================

st.markdown(
    """
    <style>
    body {
        background: #0e1117 !important;
        color: #f5f5f5 !important;
    }

    .chat-message {
        margin-bottom: 25px;
        display: flex;
        gap: 15px;
        align-items: flex-start;
    }

    .avatar {
        width: 42px;
        height: 42px;
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 22px;
        background: #ffffff22;
    }

    .bubble-user {
        max-width: 70%;
        padding: 14px 18px;
        background: #4b39ef;
        color: white;
        border-radius: 18px 18px 4px 18px;
        box-shadow: 0 3px 12px #00000040;
    }

    .bubble-assistant {
        max-width: 70%;
        padding: 14px 18px;
        background: linear-gradient(135deg, #7a1fa2, #c2185b);
        color: white;
        border-radius: 18px 18px 18px 4px;
        box-shadow: 0 3px 12px #00000050;
    }

    .typing {
        width: 45px;
        height: 20px;
        display: flex;
        justify-content: space-between;
    }
    .typing span {
        width: 8px;
        height: 8px;
        background: #ffffffaa;
        border-radius: 50%;
        animation: bounce 1.3s infinite;
    }
    @keyframes bounce {
        0%, 80%, 100% { transform: scale(0); }
        40% { transform: scale(1); }
    }
    .typing span:nth-child(2) { animation-delay: .2s; }
    .typing span:nth-child(3) { animation-delay: .4s; }
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# 🧠 Load Embeddings
# =========================================================

@st.cache_resource(show_spinner=True)
def load_embeddings():
    return SentenceTransformer(EMBED_MODEL_NAME)

embedding_model = load_embeddings()


# =========================================================
# 🔧 Utility Functions
# =========================================================
def clean_think(raw: str) -> str:
    while True:
        s = raw.find("<think>")
        if s == -1:
            return raw
        e = raw.find("</think>", s)
        if e == -1:
            return raw[:s]
        raw = raw[:s] + raw[e + len("</think>"):]


def split_text(text: str, size: int = 800, overlap: int = 200):
    text = text.replace("\r", "").replace("\n", " ")
    out = []
    start = 0
    while start < len(text):
        out.append(text[start:start + size])
        start += size - overlap
    return out


def parse_pdf_from_path(path: str, src: str):
    docs = []
    try:
        reader = PdfReader(path)
    except Exception:
        return docs

    for i, page in enumerate(reader.pages, 1):
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""
        text = text.strip()
        if not text:
            continue
        for chunk in split_text(text):
            docs.append({"text": chunk, "source": f"{src} - p{i}"})
    return docs


def load_pdfs_from_dir(folder: str):
    docs = []
    if not os.path.isdir(folder):
        return docs
    for f in os.listdir(folder):
        if f.lower().endswith(".pdf"):
            docs += parse_pdf_from_path(os.path.join(folder, f), f"data/{f}")
    return docs


def load_uploaded(files):
    docs = []
    for f in files:
        try:
            reader = PdfReader(BytesIO(f.read()))
        except Exception:
            continue

        for i, page in enumerate(reader.pages, 1):
            try:
                text = page.extract_text() or ""
            except Exception:
                text = ""
            text = text.strip()
            if not text:
                continue
            for chunk in split_text(text):
                docs.append({"text": chunk, "source": f"upload/{f.name} - p{i}"})
    return docs


def build_faiss(docs):
    if not docs:
        return None, [], []

    texts = [d["text"] for d in docs]
    meta = [{"source": d["source"]} for d in docs]

    emb = embedding_model.encode(texts, normalize_embeddings=True)
    emb = np.asarray(emb, dtype="float32")

    idx = faiss.IndexFlatIP(emb.shape[1])
    idx.add(emb)

    return idx, texts, meta


# =========================================================
# 🧠 Build Vector Index
# =========================================================
def ensure_index(uploaded):
    files_tag = [(f.name, f.size) for f in uploaded]
    prev = st.session_state.get("file_ids")

    if "faiss" not in st.session_state or files_tag != prev:
        with st.spinner("Building embeddings..."):
            docs = load_pdfs_from_dir(DATA_FOLDER)
            docs += load_uploaded(uploaded)

            idx, texts, meta = build_faiss(docs)

            st.session_state.faiss = idx
            st.session_state.texts = texts
            st.session_state.meta = meta
            st.session_state.file_ids = files_tag


def search(query: str, k: int = 4):
    idx = st.session_state.get("faiss")
    txt = st.session_state.get("texts", [])
    meta = st.session_state.get("meta", [])

    if idx is None or not txt:
        return []

    q = embedding_model.encode([query], normalize_embeddings=True)
    q = np.asarray(q, dtype="float32")

    d, i = idx.search(q, min(k, len(txt)))
    results = []

    for score, idx_ in zip(d[0], i[0]):
        if 0 <= idx_ < len(txt):
            results.append(
                {
                    "text": txt[idx_],
                    "source": meta[idx_]["source"],
                    "score": float(score),
                }
            )
    return results


def build_messages(user_input: str, chunks):
    msgs = [{"role": "system", "content": BASE_SYSTEM_PROMPT}]
    if chunks:
        joined = "\n\n---\n\n".join(c["text"] for c in chunks)
        msgs.append({"role": "system", "content": f"PDF Context:\n{joined}"})

    for m in st.session_state.history:
        msgs.append(m)

    return msgs


# =========================================================
# 📘 Sidebar
# =========================================================
st.sidebar.title("📄 Documents & Controls")

# Uploader key so we can fully reset files
if "uploader_key" not in st.session_state:
    st.session_state.uploader_key = 0

uploaded_files = st.sidebar.file_uploader(
    "Upload PDFs",
    type=["pdf"],
    accept_multiple_files=True,
    key=f"uploader_{st.session_state.uploader_key}",
)

ensure_index(uploaded_files)
num_chunks = len(st.session_state.get("texts", []))

if num_chunks == 0:
    st.markdown("""
    <style>
    .upload-warning {
        margin-top: 30px;
        padding: 25px;
        text-align: center;
        border-radius: 16px;
        background: linear-gradient(135deg, #7a1fa255, #c2185b55);
        border: 1px solid #c2185b;
        color: #fff;
        font-size: 20px;
        font-weight: 600;
        animation: fadeIn 1.2s ease, glowPulse 2s infinite ease-in-out;
    }

    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(10px); }
        to   { opacity: 1; transform: translateY(0); }
    }

    @keyframes glowPulse {
        0%   { box-shadow: 0 0 4px #c2185b44; }
        50%  { box-shadow: 0 0 14px #c2185baa; }
        100% { box-shadow: 0 0 4px #c2185b44; }
    }
    </style>

    <div class="upload-warning">
        📄 Please upload at least one PDF to start chatting with the assistant.
    </div>
    """, unsafe_allow_html=True)

st.sidebar.info(f"Indexed chunks: **{len(st.session_state.get('texts', []))}**")


# RESET CHAT BUTTON
if st.sidebar.button("🧹 Reset Chat"):
    st.session_state.history = []
    st.rerun()

# RESET EVERYTHING BUTTON
if st.sidebar.button("🗑 Reset All (Clear Index + Files)"):
    # clear RAG-related state
    for key in ["faiss", "texts", "meta", "file_ids", "history"]:
        if key in st.session_state:
            del st.session_state[key]

    # bump uploader key so file_uploader resets
    st.session_state.uploader_key += 1

    st.rerun()


# =========================================================
# 💬 Chat UI
# =========================================================

st.markdown(
    "<h1 style='text-align:center; margin-top:-20px;'>🤖 RAG AI Assistant</h1>",
    unsafe_allow_html=True,
)

if "history" not in st.session_state:
    st.session_state.history = []

# Display chat history
for msg in st.session_state.history:
    avatar = "😎" if msg["role"] == "user" else "🤖"
    bubble = "bubble-user" if msg["role"] == "user" else "bubble-assistant"

    st.markdown(
        f"""
        <div class="chat-message">
            <div class="avatar">{avatar}</div>
            <div class="{bubble}">{msg['content']}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# =========================================================
# 📝 User Input
# =========================================================

# Disable chat if no chunks exist

if num_chunks == 0:
    user_input = st.chat_input(
        "Upload PDFs first to start chatting...",
        disabled=True
    )
else:
    user_input = st.chat_input("Type your message here...")

if user_input:
    st.session_state.history.append({"role": "user", "content": user_input})
    # Get previous user question to provide context
    last_user_msg = ""
    for m in reversed(st.session_state.history):
        if m["role"] == "user":
            last_user_msg = m["content"]
            break

    # Reformulate query for retrieval
    effective_query = user_input
    if len(user_input.split()) <= 3:  # likely a follow-up like "explain more"
        effective_query = last_user_msg + " " + user_input
    

    chunks = search(effective_query, k=4)

    # HARD FILTER — if no retrieved context at all → always "I don't know"
    if not chunks:
        st.session_state.history.append(
            {"role": "assistant", "content": "I don't know"}
        )
        st.rerun()

    msgs = build_messages(user_input, chunks)

    # Typing animation
    typing = st.empty()
    typing.markdown(
        """
        <div class="chat-message">
            <div class="avatar">🤖</div>
            <div class="bubble-assistant">
                <div class="typing"><span></span><span></span><span></span></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    final = ""
    try:
        stream = groq_client.chat.completions.create(
            model=GROQ_MODEL_NAME,
            messages=msgs,
            max_tokens=800,
            temperature=0.2,
            stream=True,
        )

        for chunk in stream:
            delta = chunk.choices[0].delta
            if delta and delta.content:
                final += delta.content
                cleaned = clean_think(final)
                typing.markdown(
                    f"""
                    <div class="chat-message">
                        <div class="avatar">🤖</div>
                        <div class="bubble-assistant">{cleaned}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    except Exception as e:
        final = f"⚠️ Error: {e}"

    st.session_state.history.append(
        {"role": "assistant", "content": clean_think(final)}
    )

    st.rerun()
