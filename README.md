# Folio — Chat with Your Textbook/Research Paper

[![CI](https://github.com/Athaher-Sayem/Rag-Document/actions/workflows/ci.yml/badge.svg)](https://github.com/Athaher-Sayem/Rag-Document/actions/workflows/ci.yml)

A citation-grade RAG app for PDFs. Ingest academic papers, textbooks, or
technical manuals and ask complex questions across them. Answers are grounded
strictly in retrieved context and cite the **source file, page number, and a
verbatim quote** for every claim. Conversations keep memory of prior turns.

## How it fits together

```mermaid
flowchart TD
    P[PDF] --> X[PyMuPDF reads each page]
    X --> K[Chunks with page and section]
    K --> V[(ChromaDB)]
    Q[Question] --> C[Rewrite using the chat so far]
    C --> R[Find different, relevant chunks]
    V --> R
    R --> M[OpenAI or Anthropic]
    M --> A[Streamed answer]
    R --> S[Source, page and quote]
    S --> A
```

## Stack

- **Backend:** FastAPI
- **RAG:** LangChain (LCEL), ChromaDB, PyMuPDF
- **LLM:** OpenAI (default) or Anthropic — configurable
- **Embeddings:** OpenAI `text-embedding-3-small`
- **Frontend:** Jinja2 templates + vanilla JS (SSE streaming), sage/forest/emerald design system

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows
pip install -r requirements.txt

copy .env.example .env            # then set OPENAI_API_KEY (and provider)
python run.py                     # http://127.0.0.1:8000
```

On first launch the seed paper in `data/seed/sample.pdf` is indexed so the
landing demo works immediately. Upload your own PDFs from `/documents`.

## Surfaces

| Route | What it is |
|---|---|
| `/` | Analytics-style landing page (animated citation trace, live metrics, demo) |
| `/chat` | Full chat app — streaming answers, citations rail, source scoping |
| `/documents` | Library — drag-drop upload, indexed-doc table, remove with undo |

## How it works

1. **Ingest** — `PyMuPDF` extracts per-page text and detects headings. Chunks
   carry `source`, `page`, `section`, and `chunk_index`.
2. **Retrieve** — chunks are embedded into ChromaDB; MMR retrieval returns
   diverse chunks, optionally scoped to one document.
3. **Cite** — a condense step rewrites follow-ups using chat history, the model
   answers only from context with inline `[file, p.N]` markers, and citations
   are derived from the retrieved chunks (so quotes are exact spans).

## Configuration

See `.env.example`. Key values:

- `LLM_PROVIDER` — `openai` or `anthropic`
- `OPENAI_API_KEY` / `ANTHROPIC_API_KEY`
- `LLM_MODEL` — leave empty for `gpt-4o-mini` or `claude-haiku-5-5`
- `CHUNK_SIZE`, `CHUNK_OVERLAP`, `RETRIEVER_K`, `FETCH_K`, `MMR_LAMBDA`, `MEMORY_WINDOW`

## Tests

```bash
pytest
```

The tests need no API key. They use a stand-in model and embeddings that count
words, so they check the search and the web API, not the quality of the answers.

## Notes

- There is no login. Everybody who can open the app can read, add and delete
  documents, so keep it on your own computer.
- My newer project [marginalia](https://github.com/Athaher-Sayem/marginalia) goes
  further with the same idea and runs online.

- Fonts (Space Grotesk, DM Sans) are **self-hosted** in `app/static/fonts/` so
  no third-party font CDN is contacted on this local tool.
- Conversation memory is in-process. For multi-worker deployments, swap
  `app/memory/store.py` for a Redis/Postgres-backed message history.
- Stretch goals (not in baseline): cross-encoder re-ranking and an embedded
  PDF page viewer that jumps a citation to its highlighted page.

## Licence

[MIT](LICENSE).
