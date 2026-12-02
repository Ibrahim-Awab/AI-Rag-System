# DocQA — Intelligent Document Q&A (RAG)

Upload your documents, ask questions in plain language, and get answers grounded in your files — with numbered citations you can click to see the exact passage, page and similarity score behind every claim.

A full-stack **Retrieval-Augmented Generation** application built from scratch to understand every stage of RAG: text extraction, chunking, embeddings, a vector database, cosine-similarity search, prompt construction and LLM generation. No single-call RAG framework — each stage is its own module, tested, measured and documented.

![Chat: the retrieval panel shows every candidate chunk, its cosine similarity, and why it was or wasn't used](docs/screenshots/chat.png)

*Above: an off-topic question. Nothing passes the similarity threshold, so the LLM is not called and the app says so — with the evidence. With an API key, answers show clickable `[Source N]` citations; regenerate these screenshots with `npm run screenshots` (see `frontend/e2e/screenshots.mjs`).*

<table>
  <tr>
    <td><img src="docs/screenshots/dashboard.png" alt="Dashboard" /></td>
    <td><img src="docs/screenshots/documents.png" alt="Documents library" /></td>
  </tr>
  <tr>
    <td><img src="docs/screenshots/chunk-viewer.png" alt="Chunk inspector" /></td>
    <td><img src="docs/screenshots/settings.png" alt="Retrieval settings" /></td>
  </tr>
</table>

## Features

- **Upload PDF, DOCX, PPTX, XLSX and TXT** — drag and drop, per-file progress, validation of the real file content (not just the extension), background processing with live status.
- **Semantic search** — local `all-MiniLM-L6-v2` embeddings + ChromaDB with cosine similarity: *"How many vacation days do I get?"* finds *"27 days of paid annual leave"* without sharing a keyword.
- **Grounded answers with citations** — the LLM answers only from retrieved passages; `[Source N]` chips jump to the evidence; off-topic questions get an honest "not found" **without calling the LLM**.
- **Transparent retrieval** — for every answer: which chunks were retrieved, their similarity scores, which ones the threshold rejected, the exact query used.
- **Conversations** — follow-up questions with history, isolated per conversation; retry for failed answers; per-question document filter; suggested questions generated per document.
- **Tunable at runtime** — chunk size/overlap, Top K, similarity threshold, context budget, history length; re-process documents to apply new chunk settings.
- **Inspection tools** — chunk viewer with a peek at each 384-dimensional vector, a search-debug endpoint that recomputes Chroma's scores with NumPy, and a retrieval evaluation suite.
- **Polished UI** — Next.js, light/dark mode, responsive down to phone width.

## How it works

```mermaid
flowchart LR
    subgraph Ingestion [Ingestion — once per document]
        U[Upload & validate] --> X[Extract text<br/>PyMuPDF · python-docx<br/>python-pptx · pandas] --> C[Clean] --> K[Chunk<br/>recursive splitter<br/>+ overlap] --> E[Embed<br/>MiniLM-L6-v2<br/>384-dim] --> S[(ChromaDB<br/>cosine)]
    end
    subgraph Query [Query — per question]
        Q[Question + history] --> QE[Embed] --> R[Top-K search<br/>similarity = 1 − distance<br/>threshold] --> CTX[Context<br/>dedup · token budget<br/>Source labels] --> L[LLM<br/>grounded prompt] --> A[Answer + citations]
    end
    S --> R
```

| Layer | Technology |
|---|---|
| Backend | Python 3.12, FastAPI, Pydantic v2, Uvicorn, SQLite (plain SQL) |
| Documents | PyMuPDF, python-docx, python-pptx, pandas + openpyxl |
| Embeddings & search | Sentence Transformers (`all-MiniLM-L6-v2`, CPU), ChromaDB (persistent, cosine), NumPy |
| LLM | OpenAI Chat Completions behind a swappable `LLMProvider` interface; tiktoken for token budgets |
| Frontend | Next.js 16 (App Router), React 19, TypeScript, Tailwind CSS 4, shadcn/ui, Lucide |
| Quality | pytest (341 tests), ESLint incl. React Compiler rules, Playwright end-to-end test, retrieval evaluation |
| Deployment | Docker (backend + frontend images), Docker Compose |

## Quick start

**Requirements:** Python 3.12 (on Debian/Ubuntu also `sudo apt install python3.12-venv`), Node.js 20+.

```bash
git clone https://github.com/Ibrahim-Awab/AI-Rag-System.git && cd AI-Rag-System
./dev.sh setup     # venv, CPU-only PyTorch, Python + npm dependencies, env files (~1 GB download)
./dev.sh start     # backend http://localhost:8000/docs · frontend http://localhost:3000
```

The first start downloads the embedding model (~90 MB). To get LLM answers, put an OpenAI key in **`backend/.env`** (`OPENAI_API_KEY=...`; never in `.env.example`, which is committed). Without a key, everything except writing the final answer works — upload, search, scores, citations data, and "not found" answers.

Other commands: `./dev.sh test` (backend tests + frontend lint/types), `./dev.sh e2e` (browser test), `./dev.sh eval` (retrieval experiment).

<details>
<summary><b>Run with Docker instead</b></summary>

```bash
cp backend/.env.example backend/.env   # optional: set OPENAI_API_KEY
docker compose up --build              # http://localhost:3000
```

The backend image (~2.3 GB, mostly PyTorch) bakes in the embedding model and tokenizer files, so containers work without internet access (except for the OpenAI API), and runs as a non-root user. Documents, vectors and the database live in named volumes (`docker compose down -v` deletes them). Builds use the host network, because on Ubuntu hosts with `systemd-resolved` DNS fails on Docker's default build network.
</details>

<details>
<summary><b>Manual setup (without dev.sh)</b></summary>

```bash
# Backend
cd backend
python3 -m venv .venv && source .venv/bin/activate
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu   # CPU-only first
pip install -r requirements.txt
cp .env.example .env
uvicorn app.main:app --reload

# Frontend (second terminal)
cd frontend
npm ci && cp .env.local.example .env.local
npm run dev
```
</details>

## Measured, not assumed

Retrieval is evaluated on a labelled set of 34 questions (28 answerable, mostly paraphrased; 6 not answerable) over four generated company documents, with `./dev.sh eval`:

| chunk size : overlap | Recall@5 | MRR | relevant chunk passes threshold | off-topic correctly rejected |
|---|---|---|---|---|
| 200 : 30 | 1.000 | 0.920 | 100 % | 67 % |
| 500 : 100 | 1.000 | 0.954 | 93 % | 67 % |
| **800 : 150** (default) | 1.000 | 0.954 | 93 % | 67 % |
| 1200 : 200 | 1.000 | 0.955 | 93 % | 67 % |

Findings: the right passage is almost always in the top 5 at rank 1; chunk size matters only for long multi-topic sections, where large chunks dilute a sentence's meaning below the threshold; and the threshold reliably rejects *off-topic* questions but not *near-topic* ones ("When is the CEO's birthday?"), which is why the prompt's "answer only from the context" rule is the second safeguard. Details and the threshold sweep: [technical guide, Phase 14](docs/technical-guide.md#phase-14--evaluation-and-improvements).

## Engineering notes

A few things this project surfaced — each found by a test, a measurement or a real run, and fixed:

- **Chunk overlap that silently did nothing.** Pieces keep their trailing separator, so the overlap search hit the boundary *in the trailing whitespace* and returned an empty overlap — property-based tests over random text caught it.
- **Semantic dilution, measured.** A 669-character HR policy indexed as one chunk scored 0.196 for *"Can I work from home?"* (dropped); at chunk size 300 it scored 0.315 (kept).
- **Chunk sizes are characters, the model's limit is tokens.** A 36-character URL is 17 WordPiece tokens; the embedder now counts tokens and logs when a chunk would be truncated.
- **OpenAI's real "no credits" error** arrived as `code="credit_balance_exhausted"`, not the documented `insufficient_quota` — users would have been told "rate limited, try again". Both shapes are now recognised and never retried (4.5 s → 2.3 s).
- **A logging call that could fail a whole upload**: `extra={"filename": ...}` raises `KeyError` (reserved `LogRecord` field) inside an error handler. Fixed, and a test now scans every log call.
- **Hidden network dependencies, found by running the Docker image offline**: the Hugging Face library contacts the Hub on every model load (retrying for minutes without network), and tiktoken downloads its tokenizer file on first use — which crashed every chat request with a 500. Both files are now baked into the image with offline mode on, and token counting falls back to an estimate instead of failing.
- **Test suite 6.5 min → 70 s** after profiling showed ChromaDB syncing every write to disk: in-memory ChromaDB for tests (~40× faster writes) and SQLite `synchronous = NORMAL` with WAL.

## Project structure

```
backend/
  app/
    api/routes/      documents · chat · settings · evaluation · health   (thin HTTP layer)
    services/        one module per pipeline stage: extraction → preprocessing → chunking →
                     embedding → vector_store → retrieval → context → generation → chat
    core/            config (typed settings) · logging (JSON) · exceptions (→ HTTP errors)
    db/              SQLite schema + repositories (plain SQL)
  scripts/           inspect_extraction · inspect_chunks · embedding_demo · ask · evaluate
  evaluation/        generated corpus + 34 labelled questions
  tests/             341 tests (+ real-model and real-LLM tests behind markers)
frontend/
  app/               dashboard · documents · chat/[conversationId] · settings
  components/        layout · dashboard · documents · chat · settings · ui (shadcn)
  e2e/smoke.mjs      end-to-end browser test
docs/technical-guide.md   the full guide: every phase, decision and measurement
```

## Documentation

The **[technical guide](docs/technical-guide.md)** explains the whole system in depth — for each of the 14 pipeline phases: what happens, why, the libraries involved, inputs and outputs, internals, failure handling and real examples — plus the [architectural decisions](docs/technical-guide.md#6-architectural-decisions), the [API reference](docs/technical-guide.md#8-api-reference), [configuration](docs/technical-guide.md#10-configuration), [security](docs/technical-guide.md#11-security) and [testing strategy](docs/technical-guide.md#13-testing-strategy). To put it online, the **[deployment guide](docs/deployment.md)** walks through a single AWS EC2 instance with Docker Compose and Caddy (HTTPS + password). Interactive API docs: http://localhost:8000/docs.

Useful entry points for exploring the pipeline from the command line (in `backend/`, venv active):

```bash
python scripts/inspect_extraction.py file.pdf   # raw vs cleaned text per page/section
python scripts/inspect_chunks.py file.pdf       # chunks, metadata and overlaps
python scripts/embedding_demo.py                # tokens, a real vector, cosine similarities
python scripts/ask.py "question" --show-prompt  # retrieval → context → exact prompt → answer
```

## Limitations and next steps

- Single-user, no authentication; documents are processed in-process (FastAPI background tasks) rather than by a job queue.
- Scanned PDFs are detected but not OCR'd.
- Answers are not streamed.
- Retrieval could improve with **hybrid search** (BM25 + vectors) and a **cross-encoder reranker** — the evaluation suite is in place to measure both.
