import os
from io import BytesIO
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

BASE_SYSTEM_PROMPT = (
    "You are a Retrieval-Augmented Generation (RAG) assistant. "
    "You MUST base your answers ONLY on the information provided in the retrieved PDF context. "
    "You are allowed to summarize, paraphrase, and combine information from the context to answer the question.\n\n"
    "If the context does not contain enough information to answer the question, "
    "respond with EXACTLY: \"I don't know\".\n\n"
    "You support both Arabic and English equally. "
    "If the user writes in Arabic, respond in Arabic. "
    "If the user writes in English, respond in English."
)

GROQ_API_KEY = st.secrets.get("GROQ_API_KEY", "")
if not GROQ_API_KEY:
    st.error("🚨 Missing GROQ_API_KEY in secrets.")
    st.stop()

groq_client = Groq(api_key=GROQ_API_KEY)


# =========================================================
# 🎨 DARK MODE UI
# =========================================================
st.markdown(
    """
    <style>
    body { background: #0e1117 !important; color: #f5f5f5 !important; }

    .chat-message {
        margin-bottom: 25px; display: flex; gap: 15px; align-items: flex-start;
    }
    .avatar {
        width: 42px; height: 42px; border-radius: 50%;
        display: flex; align-items: center; justify-content: center;
        font-size: 22px; background: #ffffff22;
    }
    .bubble-user {
        max-width: 70%; padding: 14px 18px; background: #4b39ef; color: white;
        border-radius: 18px 18px 4px 18px; box-shadow: 0 3px 12px #00000040;
    }
    .bubble-assistant {
        max-width: 70%; padding: 14px 18px;
        background: linear-gradient(135deg, #7a1fa2, #c2185b); color: white;
        border-radius: 18px 18px 18px 4px; box-shadow: 0 3px 12px #00000050;
    }
    .typing {
        width: 45px; height: 20px; display: flex; justify-content: space-between;
    }
    .typing span {
        width: 8px; height: 8px; background: #ffffffaa;
        border-radius: 50%; animation: bounce 1.3s infinite;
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
    """Remove <think> tags."""
    while True:
        s = raw.find("<think>")
        if s == -1:
            return raw
        e = raw.find("</think>", s)
        if e == -1:
            return raw[:s]
        raw = raw[:s] + raw[e + len("</think>"):]


def split_text(text: str, size=800, overlap=200):
    """Split long text into overlapping chunks."""
    text = text.replace("\n", " ")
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

    for i, p in enumerate(reader.pages, 1):
        try:
            txt = p.extract_text() or ""
        except:
            txt = ""
        txt = txt.strip()
        if not txt:
            continue
        for chunk in split_text(txt):
            docs.append({"text": chunk, "source": f"{src} - p{i}"})
    return docs


def load_pdfs_from_dir(folder):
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
        except:
            continue
        for i, p in enumerate(reader.pages, 1):
            try:
                txt = p.extract_text() or ""
            except:
                txt = ""
            txt = txt.strip()
            if txt:
                for chunk in split_text(txt):
                    docs.append({"text": chunk, "source": f"upload/{f.name} - p{i}"})
    return docs


def build_faiss(docs):
    if not docs:
        return None, [], []
    texts = [d["text"] for d in docs]
    meta = [{"source": d["source"]} for d in docs]
    emb = embedding_model.encode(texts, normalize_embeddings=True).astype("float32")
    idx = faiss.IndexFlatIP(emb.shape[1])
    idx.add(emb)
    return idx, texts, meta


# =========================================================
# 🧠 AI Query Rewriting
# =========================================================
def rewrite_query_with_ai(user_input: str, history: list) -> str:
    """Rewrite vague follow-up questions into full standalone queries."""
    try:
        dialogue = ""
        for m in history[-5:]:
            if m["role"] in ["user", "assistant"]:
                dialogue += f"{m['role']}: {m['content']}\n"

        prompt = f"""
Rewrite the final user question into a clear, standalone, explicit query.

Rules:
- Include the topic discussed in previous messages.
- Expand vague references: ("this", "that", "it", "explain more", "why?", "details").
- If Arabic input, rewrite in Arabic. If English, rewrite in English.
- DO NOT answer. Only rewrite.
- Return ONLY the rewritten query.

Conversation:
{dialogue}

Final user question:
{user_input}
        """

        resp = groq_client.chat.completions.create(
            model=GROQ_MODEL_NAME,
            max_tokens=120,
            temperature=0.2,
            messages=[
                {"role": "system", "content": "You rewrite vague questions with full context."},
                {"role": "user", "content": prompt},
            ],
        )

        return resp.choices[0].message.content.strip()

    except Exception:
        return user_input


# =========================================================
# 🔍 Search (FAISS)
# =========================================================
def search(query: str, k: int = 4):
    idx = st.session_state.get("faiss")
    txt = st.session_state.get("texts", [])
    meta = st.session_state.get("meta", [])

    if idx is None or not txt:
        return []

    q = embedding_model.encode([query], normalize_embeddings=True).astype("float32")
    d, i = idx.search(q, min(k, len(txt)))

    results = []
    for score, j in zip(d[0], i[0]):
        if 0 <= j < len(txt):
            results.append({"text": txt[j], "source": meta[j]["source"], "score": float(score)})
    return results


# =========================================================
# 📘 Sidebar
# =========================================================
st.sidebar.title("📄 Documents & Controls")

if "uploader_key" not in st.session_state:
    st.session_state.uploader_key = 0

uploaded_files = st.sidebar.file_uploader(
    "Upload PDFs",
    type=["pdf"],
    accept_multiple_files=True,
    key=f"uploader_{st.session_state.uploader_key}",
)


def ensure_index(uploaded_files):
    tag = [(f.name, f.size) for f in uploaded_files]
    prev = st.session_state.get("file_ids")

    if "faiss" not in st.session_state or tag != prev:
        with st.spinner("Building embeddings..."):
            docs = load_pdfs_from_dir(DATA_FOLDER)
            docs += load_uploaded(uploaded_files)
            idx, texts, meta = build_faiss(docs)
            st.session_state.faiss = idx
            st.session_state.texts = texts
            st.session_state.meta = meta
            st.session_state.file_ids = tag


ensure_index(uploaded_files)

num_chunks = len(st.session_state.get("texts", []))

# Animated Upload Warning
if num_chunks == 0:
    st.markdown("""
    <style>
    .upload-warning {
        margin-top: 30px; padding: 25px; text-align: center;
        border-radius: 16px;
        background: linear-gradient(135deg, #7a1fa255, #c2185b55);
        border: 1px solid #c2185b;
        color: #fff; font-size: 20px; font-weight: 600;
        animation: fadeIn 1.2s ease, glowPulse 2s infinite ease-in-out;
    }
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(10px); }
        to   { opacity: 1; transform: translateY(0); }
    }
    @keyframes glowPulse {
        0% { box-shadow: 0 0 4px #c2185b44; }
        50% { box-shadow: 0 0 14px #c2185baa; }
        100% { box-shadow: 0 0 4px #c2185b44; }
    }
    </style>
    <div class="upload-warning">
        📄 Please upload at least one PDF to start chatting with the assistant.
    </div>
    """, unsafe_allow_html=True)

st.sidebar.info(f"Indexed chunks: **{num_chunks}**")

# Reset Buttons
if st.sidebar.button("🧹 Reset Chat"):
    st.session_state.history = []
    st.rerun()

if st.sidebar.button("🗑 Reset All (Clear Index + Files)"):
    for k in ["faiss", "texts", "meta", "file_ids", "history"]:
        st.session_state.pop(k, None)
    st.session_state.uploader_key += 1
    st.rerun()


# =========================================================
# 💬 Chat UI
# =========================================================
st.markdown("<h1 style='text-align:center;'>🤖 RAG AI Assistant</h1>", unsafe_allow_html=True)

if "history" not in st.session_state:
    st.session_state.history = []

# Render Messages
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
if num_chunks == 0:
    user_input = st.chat_input("Upload PDFs first to start chatting...", disabled=True)
else:
    user_input = st.chat_input("Type your message...")

if user_input:
    st.session_state.history.append({"role": "user", "content": user_input})

    # AI Query Rewriting
    rewritten_query = rewrite_query_with_ai(user_input, st.session_state.history)

    # RAG Search
    chunks = search(rewritten_query)

    if not chunks:
        st.session_state.history.append({"role": "assistant", "content": "I don't know"})
        st.rerun()

    # Build LLM Messages
    msgs = [{"role": "system", "content": BASE_SYSTEM_PROMPT}]
    joined = "\n\n---\n\n".join(c["text"] for c in chunks)
    msgs.append({"role": "system", "content": f"PDF Context:\n{joined}"})
    msgs.extend(st.session_state.history)

    # Typing animation placeholder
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

    # Stream Groq Response
    final = ""
    try:
        stream = groq_client.chat.completions.create(
            model=GROQ_MODEL_NAME,
            messages=msgs,
            max_tokens=800,
            temperature=0.1,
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

    st.session_state.history.append({"role": "assistant", "content": clean_think(final)})
    st.rerun()
