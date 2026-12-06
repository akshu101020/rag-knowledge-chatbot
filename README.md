# RAG-Based Knowledge Base Chatbot

A chatbot that answers questions from your own documents using **retrieval-augmented generation (RAG)**. Upload PDFs, Markdown, text, CSV, JSON, HTML or DOCX files. The system chunks them, embeds them, indexes them in **FAISS**, and answers questions with an **LLM** grounded in the retrieved passages. Every answer carries numbered citations.

**Stack:** Python · LangChain (LCEL) · FAISS · OpenAI / Ollama · FastAPI · vanilla JS chat UI · Docker

## Features

- **Ingestion pipeline:**
  - Loaders for 8 file types.
  - Text cleaning that fixes whitespace and words hyphenated across PDF line breaks.
  - Markdown-aware chunking that keeps each heading path as metadata.
  - Recursive character splitting with overlap.
  - Content-hash de-duplication: re-uploading the same file is a no-op, and a changed file with the same name replaces the old version.
- **Semantic index:**
  - A persistent FAISS index with stable chunk IDs, so documents can be **deleted** from the index.
  - A JSON manifest records each document.
- **Retrieval:**
  - Cosine relevance scores on L2-normalised vectors.
  - **Maximal Marginal Relevance (MMR)** to diversify context.
  - An optional relevance threshold to drop weak matches.
- **Query pipeline (LCEL):**
  - Condenses follow-up questions using the chat history.
  - Retrieves passages and builds a grounded prompt with numbered sources.
  - The LLM answers with inline citations `[1]`, and says when the answer isn't in the documents.
- **Streaming:** token streaming over Server-Sent Events, with a chat UI that has drag-and-drop upload and clickable citations.
- **Pluggable providers:** OpenAI, Ollama (fully local) or HuggingFace embeddings. An **offline mode** (hashing embeddings plus extractive answers) needs no API key, which makes the project runnable anywhere and its tests deterministic.
- **Evaluation harness:** `eval/run_eval.py` reports hit@k, MRR and answer match on a labelled QA set.
- **CLI:** `ingest`, `ask`, `chat`, `list`, `delete`, `reset`, `serve`.
- **Tests:** 35 pytest tests cover loaders, chunking, the index lifecycle, retrieval, the LLM chain (with a fake chat model) and the REST API.

## Architecture

```
            ┌──────────────── Ingestion ────────────────┐
 upload ──▶ │ load ▶ clean ▶ chunk ▶ hash-dedupe ▶ embed │──▶ FAISS index + manifest.json
            └────────────────────────────────────────────┘
                                                              │
            ┌──────────────── Query (LCEL) ──────────────────▼────────────────┐
 question ─▶│ condense w/ history ▶ MMR retrieve top-k ▶ prompt w/ [n] sources │──▶ answer + citations
            │                                         ▶ LLM (stream) ▶ parse  │
            └──────────────────────────────────────────────────────────────────┘
```

## Run in VS Code

The repo includes VS Code configuration (`.vscode/`). Open the folder with **File → Open Folder**, accept the recommended extensions, then:

1. **Terminal → Run Task → `Setup: Python environment`** creates `.venv` and installs everything. It takes a few minutes, so wait for it to finish.
2. **Ctrl+Shift+P → Python: Select Interpreter** and choose `.venv`.
3. In **Run and Debug** (Ctrl+Shift+D), run **Ingest sample documents** (F5), then **Web UI** and open http://127.0.0.1:8000.

Other launch configurations: **Ask a question** (prompts for the question), **Chat in terminal**, **Evaluate retrieval quality** and **Tests**. Set breakpoints in `rag_chatbot/chain.py → ask()` to step through retrieval and generation. To use OpenAI or Ollama, copy `.env.example` to `.env` and edit it.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt

# Offline mode works out of the box
python -m rag_chatbot ingest sample_docs/
python -m rag_chatbot ask "How many vacation days do new employees get?"
python -m rag_chatbot chat          # multi-turn chat in the terminal
python -m rag_chatbot serve         # web UI at http://127.0.0.1:8000
```

### Use a real LLM

```bash
cp .env.example .env
# OpenAI
echo "RAG_LLM_PROVIDER=openai\nRAG_EMBEDDING_PROVIDER=openai\nRAG_OPENAI_API_KEY=sk-..." >> .env
# or local models with Ollama
ollama pull llama3.1 && ollama pull nomic-embed-text
echo "RAG_LLM_PROVIDER=ollama\nRAG_EMBEDDING_PROVIDER=ollama" >> .env
```

> If you change the embedding provider, re-index (`python -m rag_chatbot reset --yes`), because vectors from different models aren't comparable.

### Docker

```bash
docker compose up --build                 # http://localhost:8000
docker compose --profile ollama up        # also starts a local Ollama server
```

## REST API

| Method | Path | Description |
|---|---|---|
| POST | `/api/documents` | Upload one or more files (multipart field `files`) |
| GET | `/api/documents` | List indexed documents |
| DELETE | `/api/documents/{doc_id}` | Remove a document and its chunks |
| POST | `/api/chat` | `{question, session_id?}` → `{answer, sources[], session_id}` |
| POST | `/api/chat/stream` | Same input. SSE events: `session`, `sources`, `token`, `done` |
| DELETE | `/api/sessions/{id}` | Clear conversation history |
| GET | `/api/health` | Mode, providers, document and chunk counts |

## Evaluation

```bash
python eval/run_eval.py --k 4
# mode=extractive embeddings=hashing chunks=17
# hit@4: 92.86%   MRR: 0.893   answer match: 92.86%
```

The offline baseline uses lexical hashing embeddings. Switch to OpenAI or Ollama embeddings to measure real semantic retrieval on your own QA set.

## Tests

```bash
pytest -v
```

## Project structure

```
rag_chatbot/
  ingestion/loaders.py    # file → Documents (pdf, md, txt, csv, json, html, docx)
  ingestion/pipeline.py   # chunking, dedupe, manifest, add/delete
  vectorstore.py          # FAISS wrapper: persistence, MMR search, relevance scores
  embeddings.py           # provider factory + offline HashingEmbeddings
  llm.py                  # chat model factory (OpenAI / Ollama)
  chain.py                # LCEL condense → retrieve → answer, streaming, extractive fallback
  service.py              # KnowledgeBase facade + session store
  api.py                  # FastAPI + SSE
  cli.py                  # Typer CLI
  static/index.html       # chat UI
eval/                     # QA set + metrics script
sample_docs/              # demo knowledge base
tests/
```
