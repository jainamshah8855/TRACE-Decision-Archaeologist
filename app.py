import os
from pathlib import Path
import tempfile
import streamlit as st
from dotenv import load_dotenv
from trace.ingestion import load_documents, SUPPORTED
from trace.retrieval import HybridIndex
from trace.reasoning import answer_question

load_dotenv()
st.set_page_config(page_title="TRACE | Decision Archaeologist", page_icon="🧭", layout="wide")
st.title("🧭 TRACE")
st.caption("The Decision Archaeologist · Evidence-grounded RAG for reconstructing decisions over time")

MODEL_NAME = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
OLLAMA_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
TOP_K = int(os.getenv("TOP_K", "8"))

@st.cache_resource
def get_index(model_name):
    index = HybridIndex(model_name)
    index.load()
    return index

index = get_index(MODEL_NAME)

with st.sidebar:
    st.header("Knowledge base")
    uploads = st.file_uploader(
        "Upload meeting notes, reports and project docs",
        type=[x.lstrip(".") for x in SUPPORTED],
        accept_multiple_files=True,
        help="Supported: PDF, DOCX, TXT and Markdown",
    )
    if st.button("Index documents", type="primary", use_container_width=True):
        if not uploads:
            st.warning("Upload at least one document first.")
        else:
            with st.spinner("Extracting, chunking and embedding documents..."):
                with tempfile.TemporaryDirectory() as tmp:
                    paths = []
                    for upload in uploads:
                        dest = Path(tmp) / Path(upload.name).name
                        dest.write_bytes(upload.getvalue())
                        paths.append(dest)
                    records = load_documents(paths)
                errors = [r["error"] for r in records if "error" in r]
                clean = [r for r in records if "text" in r]
                index.build(clean)
                index.save()
                st.success(f"Indexed {len(clean)} evidence chunks.")
                for error in errors:
                    st.error(error)
    st.divider()
    st.markdown("**Index status**")
    st.metric("Evidence chunks loaded", len(index.records))
    st.caption(f"Embedding model: `{MODEL_NAME}`")
    st.caption(f"Generation model: `{OLLAMA_MODEL}`")
    st.caption("Data is stored locally in `data/index/`.")

col1, col2 = st.columns([1.3, 0.7])
with col1:
    st.subheader("Investigate a decision")
    question = st.text_area(
        "Ask a question about the history behind a decision",
        placeholder="Why did we reject the original pricing strategy, and what changed afterward?",
        height=100,
    )
    if st.button("Reconstruct decision", type="primary", disabled=not question.strip() or not index.records):
        with st.spinner("Searching evidence and reconstructing the decision..."):
            evidence = index.search(question, top_k=TOP_K)
            result = answer_question(question, evidence, OLLAMA_URL, OLLAMA_MODEL)
        st.markdown("### TRACE investigation")
        st.markdown(result)
        st.session_state["last_evidence"] = evidence

with col2:
    st.subheader("What TRACE looks for")
    st.markdown("- **Decision:** What was chosen?")
    st.markdown("- **Rationale:** Why was it chosen?")
    st.markdown("- **Alternatives:** What else was considered?")
    st.markdown("- **Evolution:** What changed later?")
    st.markdown("- **Assumptions:** What may no longer be true?")
    st.info("TRACE is designed to expose evidence and uncertainty, not to pretend every answer is known.")

if "last_evidence" in st.session_state:
    st.divider()
    st.subheader("Retrieved evidence")
    st.caption("Open these passages to verify the generated explanation.")
    for item in st.session_state["last_evidence"]:
        with st.expander(f"{item['citation']} {item['source']} · {item['date_hint']} · retrieval score {item['score']}"):
            st.write(item["text"])

if not index.records:
    st.divider()
    st.info("Start by uploading the sample documents from `sample_docs/` or your own project records.")
