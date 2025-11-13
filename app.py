import os
import streamlit as st
import tempfile
import pdfplumber
import docx
import requests
from dotenv import load_dotenv
from huggingface_hub import InferenceClient

from langchain_text_splitters import CharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.embeddings.base import Embeddings
from langchain_groq import ChatGroq
from langchain.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate


class HFRouterEmbeddings(Embeddings):
    def __init__(self, model: str, api_key: str):
        self.model = model
        self.api_key = api_key
        self.url = f"https://router.huggingface.co/hf-inference/embeddings/{model}"

    def _embed(self, texts):
        headers = {"Authorization": f"Bearer {self.api_key}"}
        payload = {"inputs": texts}

        res = requests.post(self.url, headers=headers, json=payload)
        if res.status_code != 200:
            raise ValueError(f"HF embeddings error {res.status_code}: {res.text}")

        data = res.json()
        return data["embeddings"]

    def embed_query(self, text: str):
        return self._embed([text])[0]

    def embed_documents(self, texts):
        return self._embed(texts)

# ==========================================================
# 1) STREAMLIT CONFIG + UI STYLES
# ==========================================================

st.set_page_config(page_title="AI RAG Knowledge Chat", page_icon="📚", layout="wide")
load_dotenv()

st.markdown(
    """
    <style>
    .stApp {
        background: radial-gradient(circle at 10% 20%, #1e293b 0, #0f172a 45%, #020617 100%);
        color: #e5e7eb;
    }
    header, footer {visibility: hidden;}
    .rag-title {
        text-align:center;
        font-size: 3rem;
        font-weight: 900;
        background: linear-gradient(90deg, #0ea5e9, #a855f7, #fb923c);
        -webkit-background-clip: text;
        color: transparent;
    }
    .bubble-user {background: linear-gradient(135deg,#22c55e,#16a34a);padding:10px;border-radius:10px;}
    .bubble-assistant {background: #0f172a;padding:10px;border-radius:10px;border:1px solid #334155;}
    </style>
    """,
    unsafe_allow_html=True
)

st.markdown("<div class='rag-title'>RAG Knowledge Chat</div>", unsafe_allow_html=True)
st.caption("Multi-file PDF/DOCX/TXT RAG with memory + Groq + HF Embeddings (Cloud Safe)")


# ==========================================================
# 2) API KEYS
# ==========================================================

def _secret(key):
    try:
        return st.secrets[key]
    except:
        return os.getenv(key)

GROQ_API_KEY = _secret("GROQ_API_KEY")
HF_API_KEY = _secret("HF_API_KEY")

if not GROQ_API_KEY:
    st.error("Missing GROQ_API_KEY")
    st.stop()

if not HF_API_KEY:
    st.error("Missing HF_API_KEY")
    st.stop()


# ==========================================================
# 3) WORKING HF EMBEDDINGS (using feature_extraction)
# ==========================================================

class HFWorkingEmbeddings(Embeddings):
    """Uses your tested working HF embedding call."""

    def __init__(self, model: str, api_key: str):
        self.model = model
        self.client = InferenceClient(api_key=api_key)

    def _flatten(self, v):
        if isinstance(v, list) and len(v) > 0 and isinstance(v[0], list):
            return v[0]  # flatten one nesting level
        return v

    def embed_query(self, text: str):
        vec = self.client.feature_extraction(text, model=self.model)
        return self._flatten(vec)

    def embed_documents(self, texts):
        return [self._flatten(self.client.feature_extraction(t, model=self.model)) for t in texts]


# ==========================================================
# 4) MEMORY
# ==========================================================

if "memory" not in st.session_state:
    st.session_state.memory = {"name": None, "language": "auto", "topics": {}}


# ==========================================================
# 5) SYSTEM PROMPT
# ==========================================================

BASE_SYSTEM_PROMPT = """
You are an AI RAG assistant. Only answer using the provided document context.

If answer is not found, reply:
"المعلومة مش موجودة في الملفات اللي رفعتها"

Memory:
- Name: {name}
- Language: {lang}
- Topics: {topics}
"""

PROMPT_TEMPLATE = """
{system_prompt}

------ CONTEXT ------
{context}
---------------------

QUESTION: {question}

FINAL ANSWER:
"""


# ==========================================================
# 6) FILE PROCESSORS
# ==========================================================

def read_pdf(path):
    text = ""
    with pdfplumber.open(path) as pdf:
        for p in pdf.pages:
            t = p.extract_text()
            if t:
                text += t + "\n"
    return text

def read_docx(path):
    doc = docx.Document(path)
    return "\n".join([p.text for p in doc.paragraphs])

def process_files(files):
    combined = ""
    for f in files:
        temp = os.path.join(tempfile.gettempdir(), f.name)
        with open(temp, "wb") as tmp:
            tmp.write(f.read())

        if f.name.endswith(".pdf"):
            combined += read_pdf(temp)
        elif f.name.endswith(".docx"):
            combined += read_docx(temp)
        else:
            combined += open(temp, encoding="utf-8", errors="ignore").read()

    return combined


# ==========================================================
# 7) FAISS VECTORSTORE
# ==========================================================

@st.cache_resource(show_spinner="Embedding & indexing files...")
def build_vectorstore(text):

    splitter = CharacterTextSplitter(chunk_size=300, chunk_overlap=50)
    docs = splitter.create_documents([text])

    embedder = HFRouterEmbeddings(
    model="intfloat/multilingual-e5-small",
    api_key=HF_API_KEY
)
    # Test
    test = embedder.embed_query("hello world")
    if not test:
        raise ValueError("HF embedding returned empty vector.")

    return FAISS.from_documents(docs, embedder)


# ==========================================================
# 8) SIDEBAR
# ==========================================================

with st.sidebar:
    st.subheader("Upload Files")
    uploaded = st.file_uploader("PDF / DOCX / TXT", type=["pdf", "docx", "txt"], accept_multiple_files=True)

    st.write("---")
    if st.button("Reset Chat"):
        st.session_state.chat = []
        st.rerun()

    if st.button("Reset Memory"):
        st.session_state.memory = {"name": None, "language": "auto", "topics": {}}
        st.success("Memory cleared.")


# ==========================================================
# 9) VECTORIZE FILES
# ==========================================================

if not uploaded:
    st.info("📥 Upload files to begin.")
    st.stop()

full_text = process_files(uploaded)

try:
    vectorstore = build_vectorstore(full_text)
except Exception as e:
    st.error(f"Embedding error: {e}")
    st.stop()

retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

llm = ChatGroq(model="openai/gpt-oss-20b", groq_api_key=GROQ_API_KEY, temperature=0)


# ==========================================================
# 10) CHAT SESSION
# ==========================================================

if "chat" not in st.session_state:
    st.session_state.chat = []


def learn_memory(q):
    ql = q.lower()

    if "my name is" in ql:
        st.session_state.memory["name"] = ql.split("my name is", 1)[1].strip()

    if "انا اسمي" in ql:
        st.session_state.memory["name"] = ql.split("انا اسمي", 1)[1].strip()

    for w in ql.split():
        st.session_state.memory["topics"][w] = st.session_state.memory["topics"].get(w, 0) + 1


# Display chat history
for m in st.session_state.chat:
    with st.chat_message(m["role"]):
        bubble = "bubble-user" if m["role"] == "user" else "bubble-assistant"
        st.markdown(f"<div class='{bubble}'>{m['content']}</div>", unsafe_allow_html=True)


# ==========================================================
# 11) HANDLE NEW USER MESSAGE
# ==========================================================

query = st.chat_input("Ask your question...")

if query:
    learn_memory(query)

    st.session_state.chat.append({"role": "user", "content": query})

    system_prompt = BASE_SYSTEM_PROMPT.format(
        name=st.session_state.memory["name"],
        lang=st.session_state.memory["language"],
        topics=st.session_state.memory["topics"],
    )

    prompt = PromptTemplate(
        template=PROMPT_TEMPLATE,
        input_variables=["context", "question"],
        partial_variables={"system_prompt": system_prompt},
    )

    qa = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        chain_type="stuff",
        return_source_documents=True,
        chain_type_kwargs={"prompt": prompt},
    )

    result = qa.invoke({"query": query})
    answer = result["result"]

    st.session_state.chat.append({"role": "assistant", "content": answer})
    st.rerun()
