import os
from io import BytesIO
from typing import List, Dict, Any, Optional

import numpy as np
import streamlit as st
import faiss
from groq import Groq
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

# =====================================
# 1) CONFIG & CONSTANTS
# =====================================

st.set_page_config(
    page_title="RAG Chat over PDFs (Groq + HF)",
    page_icon="📄",
    layout="wide",
)

# Fixed system prompt – user does NOT edit this
BASE_SYSTEM_PROMPT = (
    "You are a helpful AI assistant. "
    "You answer user questions and you can use the provided context from PDF documents. "
    "If the context is not relevant or you are not sure, say that you don't know. "
    "Be accurate and concise."
)

# Groq model name (you can change to another Groq chat model if you like)
GROQ_MODEL_NAME = "llama-3.3-70b-versatile"

# Hugging Face embedding model
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Folder for pre-existing PDFs
DATA_FOLDER = "data"


# =====================================
# 2) SECRETS & CLIENTS
# =====================================

GROQ_API_KEY = st.secrets.get("GROQ_API_KEY", os.getenv("GROQ_API_KEY", ""))

if not GROQ_API_KEY:
    st.error(
        "❌ Missing GROQ_API_KEY. "
        "Set it in Streamlit Secrets (or as an environment variable) before running."
    )
    st.stop()

groq_client = Groq(api_key=GROQ_API_KEY)


@st.cache_resource(show_spinner=True)
def load_embedding_model() -> SentenceTransformer:
    """Load the HF embedding model once per session."""
    return SentenceTransformer(EMBED_MODEL_NAME)


embedding_model = load_embedding_model()


# =====================================
# 3) SMALL HELPERS
# =====================================

def estimate_tokens(text: str) -> int:
    """Very rough token estimate for display (word-count based)."""
    if not text:
        return 0
    return len(text.split())


def clean_think(raw: str) -> str:
    """
    Remove <think> ... </think> blocks safely (for models that use them).
    Groq models generally don't emit these, but it's harmless to keep.
    """
    while True:
        start = raw.find("<think>")
        if start == -1:
            return raw

        end = raw.find("</think>", start)
        if end == -1:
            return raw[:start]

        raw = raw[:start] + raw[end + len("</think>") :]


def split_text(text: str, chunk_size: int = 800, overlap: int = 200) -> List[str]:
    """Simple character-based chunking with overlap."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    chunks: List[str] = []
    start = 0
    length = len(text)

    while start < length:
        end = min(start + chunk_size, length)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap

    return chunks


def load_pdf_from_path(path: str, label_prefix: str) -> List[Dict[str, Any]]:
    """Load and chunk a single PDF from disk."""
    docs: List[Dict[str, Any]] = []
    try:
        reader = PdfReader(path)
    except Exception as e:
        st.warning(f"⚠️ Could not read PDF '{path}': {e}")
        return docs

    for page_num, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""
        text = text.strip()
        if not text:
            continue

        for chunk in split_text(text):
            docs.append(
                {
                    "text": chunk,
                    "source": f"{label_prefix}{os.path.basename(path)} - page {page_num}",
                }
            )
    return docs


def load_pdfs_from_dir(folder_path: str) -> List[Dict[str, Any]]:
    """Load & chunk all PDFs from a local folder."""
    docs: List[Dict[str, Any]] = []
    if not os.path.isdir(folder_path):
        return docs

    for filename in os.listdir(folder_path):
        if filename.lower().endswith(".pdf"):
            full_path = os.path.join(folder_path, filename)
            docs.extend(load_pdf_from_path(full_path, label_prefix="data/"))
    return docs


def load_pdfs_from_uploaded(uploaded_files: List["st.runtime.uploaded_file_manager.UploadedFile"]) -> List[Dict[str, Any]]:
    """Load & chunk uploaded PDFs."""
    docs: List[Dict[str, Any]] = []
    for up in uploaded_files:
        try:
            file_bytes = up.read()
            reader = PdfReader(BytesIO(file_bytes))
        except Exception as e:
            st.warning(f"⚠️ Could not read uploaded PDF '{up.name}': {e}")
            continue

        for page_num, page in enumerate(reader.pages, start=1):
            try:
                text = page.extract_text() or ""
            except Exception:
                text = ""
            text = text.strip()
            if not text:
                continue

            for chunk in split_text(text):
                docs.append(
                    {
                        "text": chunk,
                        "source": f"upload/{up.name} - page {page_num}",
                    }
                )
    return docs


def build_faiss_index(docs: List[Dict[str, Any]]):
    """Build a FAISS index + metadata from a list of doc dicts."""
    if not docs:
        return None, [], []

    texts = [d["text"] for d in docs]
    metadatas = [{"source": d["source"]} for d in docs]

    embeddings = embedding_model.encode(
        texts,
        show_progress_bar=True,
        normalize_embeddings=True,
    )
    embeddings = np.asarray(embeddings, dtype="float32")
    dim = embeddings.shape[1]

    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    return index, texts, metadatas


def ensure_rag_index(uploaded_files: Optional[List["st.runtime.uploaded_file_manager.UploadedFile"]] = None):
    """
    Build / rebuild the FAISS index when:
    - First run
    - Uploaded PDFs changed (names + sizes)
    """
    uploaded_files = uploaded_files or []

    # Represent uploads by (name, size) so we can detect changes
    uploaded_id = [(f.name, f.size) for f in uploaded_files]
    prev_uploaded_id = st.session_state.get("uploaded_file_ids")

    need_rebuild = False
    if "faiss_index" not in st.session_state:
        need_rebuild = True
    elif uploaded_id != prev_uploaded_id:
        need_rebuild = True

    if not need_rebuild:
        return

    with st.spinner("🔧 Building vector index from PDFs..."):
        docs: List[Dict[str, Any]] = []
        # Base PDFs from data/ folder
        docs.extend(load_pdfs_from_dir(DATA_FOLDER))
        # Uploaded PDFs
        if uploaded_files:
            docs.extend(load_pdfs_from_uploaded(uploaded_files))

        if docs:
            index, texts, metadatas = build_faiss_index(docs)
            st.session_state.faiss_index = index
            st.session_state.texts = texts
            st.session_state.metadatas = metadatas
            st.session_state.rag_num_chunks = len(texts)
            st.session_state.rag_num_docs = len(
                {m["source"].split(" - page")[0] for m in metadatas}
            )
        else:
            st.session_state.faiss_index = None
            st.session_state.texts = []
            st.session_state.metadatas = []
            st.session_state.rag_num_chunks = 0
            st.session_state.rag_num_docs = 0

        st.session_state.uploaded_file_ids = uploaded_id


def get_relevant_chunks(query: str, k: int = 4) -> List[Dict[str, Any]]:
    """Return top-k relevant chunks from FAISS index."""
    index = st.session_state.get("faiss_index")
    texts = st.session_state.get("texts") or []
    metadatas = st.session_state.get("metadatas") or []

    if index is None or not texts:
        return []

    k = min(k, len(texts))
    query_emb = embedding_model.encode(
        [query],
        show_progress_bar=False,
        normalize_embeddings=True,
    )
    query_emb = np.asarray(query_emb, dtype="float32")

    distances, indices = index.search(query_emb, k)
    results: List[Dict[str, Any]] = []

    for score, idx in zip(distances[0], indices[0]):
        if idx < 0 or idx >= len(texts):
            continue
        results.append(
            {
                "text": texts[idx],
                "source": metadatas[idx]["source"],
                "score": float(score),
            }
        )

    return results


def build_llm_messages(user_input: str, retrieved_chunks: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    """
    Build messages for Groq LLM: system prompt + (optional) context + chat history.
    """
    # Base system message
    messages: List[Dict[str, str]] = [
        {"role": "system", "content": BASE_SYSTEM_PROMPT}
    ]

    # Inject context as a separate system message (only for this turn)
    if retrieved_chunks:
        context_block = "\n\n---\n\n".join(c["text"] for c in retrieved_chunks)
        messages.append(
            {
                "role": "system",
                "content": f"Here is context extracted from PDF documents:\n\n{context_block}",
            }
        )

    # Add prior conversation (excluding any stored system messages)
    for msg in st.session_state.messages:
        if msg["role"] in ("user", "assistant"):
            messages.append({"role": msg["role"], "content": msg["content"]})

    # The latest user message is already in st.session_state.messages
    # so we don't need to append it again.

    return messages


# =====================================
# 4) UI LAYOUT: HEADER & SIDEBAR
# =====================================

st.markdown(
    "<h1 style='text-align:center;'>📚 RAG Chat over PDFs</h1>",
    unsafe_allow_html=True,
)
st.markdown(
    "<p style='text-align:center;'>Embeddings by Hugging Face · LLM by Groq · Chat over local & uploaded PDFs</p>",
    unsafe_allow_html=True,
)
st.write("---")

# Sidebar
st.sidebar.title("Settings & Files")

uploaded_files = st.sidebar.file_uploader(
    "Upload PDF files",
    type=["pdf"],
    accept_multiple_files=True,
    help="These will be merged with any PDFs found in the `data/` folder.",
)

# Build / update vector index
ensure_rag_index(uploaded_files)

num_docs = st.session_state.get("rag_num_docs", 0)
num_chunks = st.session_state.get("rag_num_chunks", 0)

if num_docs:
    st.sidebar.success(
        f"Indexed **{num_docs}** PDFs\n\nChunks in index: **{num_chunks}**"
    )
else:
    st.sidebar.info(
        "No PDFs found yet. Add PDFs to the `data/` folder or upload some here."
    )

# Reset chat
if st.sidebar.button("Reset conversation"):
    st.session_state.messages = []
    st.experimental_rerun()


# =====================================
# 5) INIT SESSION STATE
# =====================================

if "messages" not in st.session_state:
    st.session_state.messages = []

# =====================================
# 6) RENDER CHAT HISTORY
# =====================================

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])


# =====================================
# 7) HANDLE NEW USER MESSAGE + RAG + GROQ
# =====================================

user_input = st.chat_input("Ask something about your PDFs (or anything)...")

if user_input:
    # 1) Store and render user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # 2) Retrieve context from vector index
    retrieved_chunks = get_relevant_chunks(user_input, k=4)

    # 3) Prepare streaming reply
    raw_reply = ""
    visible_reply = ""
    output_tokens = 0

    with st.chat_message("assistant"):
        text_placeholder = st.empty()
        tokens_placeholder = st.empty()

        # We'll display sources after streaming finishes
        try:
            messages_for_llm = build_llm_messages(user_input, retrieved_chunks)

            stream = groq_client.chat.completions.create(
                model=GROQ_MODEL_NAME,
                messages=messages_for_llm,
                temperature=0.2,
                max_tokens=1024,
                stream=True,
            )

            for chunk in stream:
                choice = chunk.choices[0]
                delta = getattr(choice, "delta", None)
                if not delta or not delta.content:
                    continue

                raw_reply += delta.content
                visible_reply = clean_think(raw_reply)

                text_placeholder.markdown(visible_reply)
                output_tokens = estimate_tokens(visible_reply)
                tokens_placeholder.caption(
                    f"Output tokens (approx): {output_tokens}"
                )

        except Exception as e:
            visible_reply = f"⚠️ Error from Groq model: {e}"
            text_placeholder.markdown(visible_reply)
            output_tokens = estimate_tokens(visible_reply)
            tokens_placeholder.caption(
                f"Output tokens (approx): {output_tokens}"
            )

        # 4) Show retrieved sources under the answer (if any)
        if retrieved_chunks:
            with st.expander("📎 Retrieved context (top matches)", expanded=False):
                for i, c in enumerate(retrieved_chunks, start=1):
                    st.markdown(f"**{i}. {c['source']}**  \nScore: `{c['score']:.3f}`")
                    st.markdown(c["text"][:700] + ("..." if len(c["text"]) > 700 else ""))
                    st.markdown("---")

    # 5) Save final assistant reply
    st.session_state.messages.append(
        {"role": "assistant", "content": visible_reply}
    )
