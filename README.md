# TRACE — The Decision Archaeologist

**An evidence-grounded RAG system that reconstructs why decisions were made, how they changed, and whether their original assumptions still hold.**

TRACE is an original portfolio project concept. This repository contains a runnable MVP, not a claim that no similar system exists anywhere.

## What makes TRACE different?

Most document chatbots retrieve passages to answer a question. TRACE organizes retrieved evidence around a **decision over time**:

- indexes meeting notes, project documents, PDFs, DOCX, Markdown and text files;
- retrieves evidence using hybrid semantic + keyword search;
- groups evidence by source and date clues;
- asks a local LLM to reconstruct the decision, rationale, alternatives, changes and unresolved assumptions;
- displays source snippets so readers can verify the answer.

## Architecture

```text
Documents
   |
   v
Extract text -> chunk with source metadata
   |
   v
Sentence-Transformers embeddings ---- BM25 keyword index
                 |                         |
                 +------ Hybrid retrieval -+
                              |
                       Evidence snippets
                              |
                    Ollama local LLM (optional)
                              |
                 Decision timeline + citations
```

## Quick start

### 1. Create an environment

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. (Recommended) Install Ollama and pull a model

Install Ollama from https://ollama.com, then run:

```bash
ollama pull llama3.2
ollama serve
```

TRACE uses Ollama at `http://localhost:11434` by default. You can change this in `.env`.

### 3. Launch TRACE

```bash
streamlit run app.py
```

Upload documents in the sidebar, click **Index documents**, then ask questions such as:

- "Why did we move from a freemium plan to usage-based pricing?"
- "What concerns led us to postpone the mobile launch?"
- "Which assumptions behind the original decision have since changed?"

For a quick demo, use the sample files in `sample_docs/`.

## Configuration

Copy `.env.example` to `.env` and adjust:

```env
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3.2
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
TOP_K=8
```

If Ollama is unavailable, TRACE still retrieves and displays ranked evidence, with an extractive evidence summary. This fallback is not equivalent to LLM-generated reasoning.

## Project structure

```text
TRACE-Decision-Archaeologist/
├── app.py
├── trace/
│   ├── __init__.py
│   ├── ingestion.py
│   ├── retrieval.py
│   └── reasoning.py
├── sample_docs/
├── data/                 # created locally; ignored by Git
├── .env.example
├── requirements.txt
└── .gitignore
```

## Current MVP limitations

- Date extraction uses document metadata and simple date-pattern matching; it is not a full temporal knowledge graph.
- Contradictions are surfaced only when the LLM can identify conflicting evidence in retrieved passages.
- Retrieval quality depends on document quality, chunking and the embedding model.
- The app is designed for local experimentation. Do not upload confidential company documents to an untrusted machine.
- Ollama output can be wrong. Always inspect the cited source passages.

## Suggested next milestones

1. Add a decision/entity graph (Neo4j or NetworkX).
2. Add cross-encoder reranking and configurable hybrid weights.
3. Add explicit contradiction detection with claim extraction.
4. Add temporal validity intervals and decision versioning.
5. Evaluate retrieval with a small gold dataset (Recall@k, MRR, nDCG) and answer faithfulness.

## GitHub publishing

```bash
git init
git add .
git commit -m "Build TRACE decision archaeology RAG MVP"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/trace-decision-archaeologist.git
git push -u origin main
```

Add screenshots and a short demo GIF to the README after running the app.
