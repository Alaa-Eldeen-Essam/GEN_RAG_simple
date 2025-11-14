# app.py
import os
import glob
import tempfile
import streamlit as st
from pathlib import Path
from typing import List, Tuple

# LangChain / vector & LLM
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain.chains import RetrievalQA

# PDF parsing
from PyPDF2 import PdfReader

# =========================
# Streamlit + Secrets setup
# =========================

st.set_page_config(page_title="RAG PDF Chat (Groq + HuggingFace)", page_icon="🤖", layout="wide")

# Streamlit Cloud / local secrets
HUGGINGFACE_API_KEY = st.secrets.get("HUGGINGFACE_API_KEY", os.getenv("HUGGINGFACE_API_KEY", ""))
GROQ_API_KEY = st.secrets.get("GROQ_API_KEY", os.getenv("GROQ_API_KEY", ""))

if not HUGGINGFACE_API_KEY:
    st.error("❌ Missing HUGGINGFACE_API_KEY (set Streamlit secret or env var).")
    st.stop()

if not GROQ_API_KEY:
    st.error("❌ Missing GROQ_API_KEY (set Streamlit secret or env var).")
    st.stop()

# Make available to HuggingFace libs that read HF tokens
os.environ["HUGGINGFACEHUB_API_TOKEN"] = HUGGINGFACE_API_KEY
# Make available to langchain_groq
os.environ["GROQ_API_KEY"] = GROQ_API_KEY

# =========================
# Utility: extract text from PDF
# =========================
def pdf_to_text(path_or_bytes) -> str:
    """
    Accepts a file path or a byte stream (uploaded file .read()) and returns extracted text.
    """
    try:
        if isinstance(path_or_bytes, (bytes, bytearray)):
            # write to temp file for PyPDF2
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(path_or_bytes)
                tmp_path = tmp.name
            reader = PdfReader(tmp_path)
            # optional: delete tmp file later
            os.unlink(tmp_path)
        else:
            reader = PdfReader(path_or_bytes)

        texts = []
        for pageno, page in enumerate(reader.pages):
            try:
                texts.append(page.extract_text() or "")
            except Exception:
                # best-effort, skip page if extraction fails
                continue
        return "\n\n".join(texts)
    except Exception as e:
        st.error(f"Failed to read PDF: {e}")
        return ""

# =========================
# RAG: indexing / embeddings
# =========================
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # small, practical; change if you prefer
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

def create_vectorstore_from_texts(texts: List[str], metadatas: List[dict]):
    emb = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    docs = []
    for t, m in zip(texts, metadatas):
        docs.append({"page_content": t, "metadata": m})
    # Using FAISS from langchain_community.vectorstores
    vectorstore = FAISS.from_documents(documents=docs, embedding=emb)
    return vectorstore

def split_text_and_build_docs(source_text: str, metadata: dict) -> List[Tuple[str, dict]]:
    splitter = CharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = splitter.split_text(source_text)
    docs = []
    for i, chunk in enumerate(chunks):
        m = metadata.copy()
        m["_chunk"] = i
        docs.append((chunk, m))
    return docs

# =========================
# Session state initialization
# =========================
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = set()
if "docs_count" not in st.session_state:
    st.session_state.docs_count = 0
if "qa_chain" not in st.session_state:
    st.session_state.qa_chain = None

# =========================
# UI Layout
# =========================
st.title("📚 PDF RAG Chat — Groq + HuggingFace")
st.write("Upload PDFs or place PDFs in the `data/` folder. The app will create embeddings and allow you to ask questions grounded in your PDFs.")

col_left, col_right = st.columns([1, 2])

with col_left:
    st.header("Indexing")
    st.write("1) Upload PDFs or 2) Index `data/` folder (preloaded).")
    uploaded_files = st.file_uploader("Upload PDF(s)", type=["pdf"], accept_multiple_files=True)

    reindex = st.button("Rebuild index from scratch (clear & re-index data/ + uploaded)")
    only_index_data_folder = st.button("Index PDFs in `data/` folder (no uploaded files)")

    st.markdown("---")
    st.write(f"Indexed documents: **{st.session_state.docs_count}**")
    if st.session_state.vectorstore:
        st.write("Vectorstore: in-memory (session).")
        if st.button("Clear index"):
            st.session_state.vectorstore = None
            st.session_state.indexed_files = set()
            st.session_state.docs_count = 0
            st.session_state.qa_chain = None
            st.experimental_rerun()

with col_right:
    st.header("Chat")
    st.write("Ask a question and results will be retrieved from the indexed PDFs.")
    user_query = st.chat_input("Type your question here...")

# =========================
# Helper to gather files to index
# =========================
def gather_files_to_index(use_data_folder: bool, uploaded_files_list):
    files = []
    # 1) data folder
    if use_data_folder:
        data_dir = Path("data")
        if data_dir.exists():
            for p in data_dir.glob("**/*.pdf"):
                if p.is_file():
                    files.append({"source": str(p), "type": "path"})
    # 2) uploaded
    for up in uploaded_files_list or []:
        files.append({"source": up, "type": "uploaded"})
    return files

# =========================
# Build / rebuild vectorstore
# =========================
def build_or_update_index(files: List[dict], reset: bool = False):
    """
    files: list of dicts with {'source': path_or_uploaded_file, 'type': 'path'|'uploaded'}
    reset: if True, start from empty
    """
    if reset or st.session_state.vectorstore is None:
        texts = []
        metadatas = []
        # new index from scratch
    else:
        # we will append to existing index by recreating a combined index
        # extract existing docs to memory first (FAISS has no direct 'add_documents' here reliably),
        # so we reconstruct using existing docs + new ones.
        existing_docs = st.session_state.vectorstore.docs if hasattr(st.session_state.vectorstore, "docs") else []
        texts = [d.page_content for d in existing_docs]  # type: ignore
        metadatas = [d.metadata for d in existing_docs]  # type: ignore

    new_docs_added = 0

    for f in files:
        src = f["source"]
        identifier = None
        try:
            if f["type"] == "path":
                identifier = str(src)
                if identifier in st.session_state.indexed_files and not reset:
                    st.info(f"Skipping already indexed file: {identifier}")
                    continue
                raw_text = pdf_to_text(str(src))
            else:
                # uploaded file: file-like
                identifier = getattr(src, "name", None) or str(hash(src))
                if identifier in st.session_state.indexed_files and not reset:
                    st.info(f"Skipping already indexed uploaded file: {identifier}")
                    continue
                raw_bytes = src.read()
                raw_text = pdf_to_text(raw_bytes)
        except Exception as e:
            st.error(f"Error reading {identifier}: {e}")
            continue

        if not raw_text.strip():
            st.warning(f"No text found in {identifier}")
            continue

        docs = split_text_and_build_docs(raw_text, {"source": identifier})
        for chunk_text, meta in docs:
            texts.append(chunk_text)
            metadatas.append(meta)
            new_docs_added += 1

        st.session_state.indexed_files.add(identifier)

    if new_docs_added == 0 and st.session_state.vectorstore is not None:
        st.success("No new documents added.")
        return

    if len(texts) == 0:
        st.info("No texts to index.")
        return

    with st.spinner("Creating embeddings and building FAISS index (this can take a little while)..."):
        vs = create_vectorstore_from_texts(texts, metadatas)
        st.session_state.vectorstore = vs
        st.session_state.docs_count = len(texts)
        st.success(f"Indexed {new_docs_added} new chunks (total chunks: {st.session_state.docs_count}).")
        # create retriever and QA chain
        retriever = vs.as_retriever(search_kwargs={"k": 3})
        # Use Groq Chat LLM
        llm = ChatGroq(model_name="openai/gpt-oss-20b", groq_api_key=GROQ_API_KEY, temperature=0)
        qa = RetrievalQA.from_chain_type(llm=llm, chain_type="stuff", retriever=retriever, return_source_documents=True)
        st.session_state.qa_chain = qa

# =========================
# React to index actions
# =========================
# Rebuild from scratch (clear)
if reindex:
    files = gather_files_to_index(use_data_folder=True, uploaded_files_list=uploaded_files)
    build_or_update_index(files=files, reset=True)

# Index only data/ folder
if only_index_data_folder:
    files = gather_files_to_index(use_data_folder=True, uploaded_files_list=[])
    build_or_update_index(files=files, reset=False)

# If user uploaded files and didn't press only_index_data_folder, automatically add them (incremental)
if uploaded_files:
    files = gather_files_to_index(use_data_folder=False, uploaded_files_list=uploaded_files)
    build_or_update_index(files=files, reset=False)

# If there is a `data/` folder and nothing indexed yet, auto-index it on startup (optional)
if not st.session_state.vectorstore:
    data_dir = Path("data")
    if data_dir.exists() and any(data_dir.glob("**/*.pdf")):
        # index silently on first load
        files = gather_files_to_index(use_data_folder=True, uploaded_files_list=[])
        build_or_update_index(files=files, reset=False)

# =========================
# Chat handling
# =========================
if user_query:
    if st.session_state.qa_chain is None:
        st.error("No index / QA chain ready. Upload PDFs or index the `data/` folder first.")
    else:
        with st.chat_message("user"):
            st.markdown(user_query)

        with st.chat_message("assistant"):
            # run retrival-augmented QA
            try:
                result = st.session_state.qa_chain({"query": user_query})
            except Exception as e:
                st.error(f"Error while querying LLM / retriever: {e}")
                st.session_state.messages = st.session_state.get("messages", [])
                st.write("Try re-indexing or check your API keys.")
            else:
                answer = result.get("result") or result.get("answer") or str(result)
                st.markdown(answer)

                # show source documents
                src_docs = result.get("source_documents", [])
                if src_docs:
                    st.markdown("**Sources:**")
                    for doc in src_docs:
                        meta = getattr(doc, "metadata", {}) or {}
                        source = meta.get("source", "unknown")
                        chunk_id = meta.get("_chunk", None)
                        snippet = doc.page_content[:600].replace("\n", " ")
                        st.markdown(f"- **{source}** (chunk: {chunk_id}) — {snippet}...")
                else:
                    st.info("No source documents returned.")

# =========================
# Small footer / tips
# =========================
st.markdown("---")
st.write(
    "Tips: 1) Put PDFs into `data/` for automatic indexing on app start. "
    "2) Rebuild index to clear old files. 3) Use small embedding model (all-MiniLM-L6-v2) for fast, cheap vectors."
)
