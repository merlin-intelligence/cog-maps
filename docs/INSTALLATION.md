# Installation and operations guide

How to install, run and deploy CogMaps, and what to know to operate it. How
the ontology features work inside is in [ONTOLOGY.md](ONTOLOGY.md).

## Architecture

*   **Web app**: FastAPI API (`cogmaps/api/`, under `/api`) serving a React + TypeScript front end (`frontend/`, built into `frontend/dist`).
*   **Vector Database**: Qdrant (Running locally via Docker)
*   **Embeddings**: SentenceTransformers (`intfloat/multilingual-e5-base`, 768-dim, multilingual). E5 `query:` / `passage:` prefixes are applied automatically by the wrapper in `cogmaps/core/embeddings.py`. Runs locally on CPU/CUDA/MPS, and is cached process-wide (single instance shared across all sessions and users).
*   **LLM Provider**: Three interchangeable backends, picked in the header of the pages that use one — **Scaleway** (`SCALEWAY_API_KEY`), **Mistral** (`MISTRAL_API_KEY`) or **Ollama** (fully local, no API key, no data leaves the machine)
*   **Processing**: ChunkNorris (parses PDF/DOCX/XLSX/CSV/MD to markdown and chunks every format uniformly), MarkItDown (PowerPoint → markdown), NLTK (Key Concept Extraction & stopwords), SciPy/NumPy (Graph Mathematics), scikit-learn (KMeans, PCA, TF-IDF for corpus analysis), wordcloud (visual term frequency)
*   **Ontologies**: [OLAF](https://github.com/merlin-intelligence/olaf) agents driven by an LLM, triples stored in Oxigraph (RDF triplestore, Docker). How the ontology features work: [ONTOLOGY.md](ONTOLOGY.md).
*   **Async Ingestion**: jobs run in a daemon thread decoupled from the browser session (`cogmaps/jobs/`). State is persisted in `user_data/jobs.db` (SQLite, WAL mode) so the UI can reconnect to a running job after a tab closure or network interruption.
*   **Multi-User**: per-user authentication with role support (regular users and admins). Collections are either **private** (namespaced `<user>_<collection>`, visible only to the owner) or **public** (namespaced `public_<collection>`, visible to all authenticated users, writable by admins only). Per-user OAuth token storage under `user_data/<user>/`.

## Prerequisites

1.  **Python 3.10+** installed.
2.  **Docker** and the **Docker Compose** plugin installed (for Qdrant and Oxigraph). On WSL2, Docker Engine installed directly in the Linux distribution works as well as Docker Desktop.
3.  **Java 11+ runtime** (Optional, for the ontology reasoner on Build ontology). OLAF runs the Pellet OWL reasoner as a Java subprocess — e.g. `sudo apt install default-jre-headless`. Without it, reasoning still runs the SPARQL integrity checks, but not the OWL consistency/satisfiability checks.
4.  **Tesseract OCR** (Optional, but recommended for processing scanned PDFs). OCR runs through ChunkNorris/PyMuPDF's integrated Tesseract — install the system Tesseract package and point `TESSDATA_PREFIX` at its `*.traineddata` files; no extra Python packages are required.

## Step 1: Clone and Environment Setup

Clone the repository and set up a Python virtual environment:

```bash
git clone https://github.com/merlin-intelligence/cog-maps.git
cd cog-maps
python -m venv venv

# On Windows
venv\Scripts\activate
# On Linux/macOS
source venv/bin/activate
```

## Step 2: Install Dependencies

Install the project in editable mode (preferred — uses `pyproject.toml` and exposes the `cogmaps-ingest` CLI):

```bash
pip install -e .
# Optional extras: gdrive, sharepoint (connectors not offered in the web interface for now), dev
pip install -e ".[gdrive,sharepoint]"
```

Alternatively, the legacy `requirements.txt` is still maintained:

```bash
pip install -r requirements.txt
```

*Note: PyTorch will install a default version. If you require specialized CUDA support, please install PyTorch according to your system specs from pytorch.org.*

## Step 3: Configure API Keys (Secrets)

CogMaps relies on external APIs for LLM generation, and Qdrant itself requires an API key (set below) before it can be started in Step 4. App-level secrets are read from environment variables, which a `.env` file at the project root provides.

### `.env` file

Copy the template and fill in your values:

```bash
cp .env.example .env
```

```dotenv
# .env
SCALEWAY_API_KEY=your_scaleway_api_key_here
MISTRAL_API_KEY=your_mistral_api_key_here    # only for the Mistral backend
SHAREPOINT_CLIENT_ID=your_azure_client_id
SHAREPOINT_CLIENT_SECRET=your_azure_client_secret
QDRANT_HOST=localhost
QDRANT_PORT=6333
# Required by docker-compose.yml — Qdrant refuses to start without it.
# Generate with: openssl rand -hex 32
QDRANT_API_KEY=your_generated_qdrant_api_key_here
# Optional: cap on documents loaded by Analyse corpus on a large collection
# — above this, a random sample is analyzed instead to bound memory use (default 3000)
# MAX_ANALYSIS_DOCUMENTS=3000
# Optional: cap on one upload to Enrich corpus in the web interface, all files
# together, in MB (default 500; nginx's client_max_body_size must allow it)
# MAX_UPLOAD_MB=500
# Optional: domain discovery on Build ontology (see ONTOLOGY.md)
# DOMAIN_DISCOVERY_MODEL=qwen3.8-27b
# DOMAIN_PROFILES_DIR=user_data/ontology/domain_profiles
# HF_TOKEN=...   # only if you need a gated local LLM
```

To create the first account on a fresh install, also set `APP_USERNAME` and
`APP_PASSWORD`: they bootstrap `user_data/users.json` the first time the app
starts, and are ignored once that file exists.

### Legacy `.streamlit/secrets.toml` (deprecated)

Older deployments kept their secrets in `.streamlit/secrets.toml` (or
`~/.streamlit/secrets.toml`). The app still reads it, as plain TOML, as a
fallback for any secret the environment doesn't set — **environment variables
take precedence** — and logs a deprecation warning when it does. A `[USERS]`
table in it still bootstraps `user_data/users.json` on first run.

Move these values to `.env`: support for this file will be removed.

> **`QDRANT_API_KEY` always needs a `.env` file** — `docker-compose.yml` reads it
> directly via shell/`.env` substitution (Docker Compose's own mechanism).

### Managing users and admins

User accounts and admin roles are stored in `user_data/users.json`. The file format is:

```json
{
  "admins": ["alice"],
  "users": {
    "alice": "pbkdf2$260000$<salt-hex>$<hash-hex>",
    "bob":   "pbkdf2$260000$<salt-hex>$<hash-hex>"
  }
}
```

**Defining admins**: add the username to the `"admins"` list. Admins can create and delete public collections; regular users cannot.

**Adding a user manually** (without going through the UI) — always go through `cogmaps.auth.users.hash_password`, never hash a password yourself (it applies a per-password salt and 260k PBKDF2 iterations):

```bash
python3 -c "
import json
from cogmaps.auth.users import hash_password

with open('user_data/users.json') as f:
    db = json.load(f)

db['users']['newuser'] = hash_password('their_password')
# db['admins'].append('newuser')  # uncomment to make them admin

with open('user_data/users.json', 'w') as f:
    json.dump(db, f, indent=2)
"
```

Older `users.json` formats (a flat `{"user": "hash"}` file, unsalted SHA-256
hashes) are still read and upgraded automatically.

### Rate limiting and sessions

Failed logins are throttled per username (5 attempts / 5 minutes, in-memory — resets on restart). A session is signed out automatically after 8 hours of inactivity, or manually via **Sign out** in the account menu.

### Choosing the LLM backend

Ask, Explore ontology and Build ontology show the backend and model in their
header; each user picks their own. `LLM_PROVIDER` only sets the default:

- **`scaleway`** (default) — cloud generation via the Scaleway Generative APIs. Requires `SCALEWAY_API_KEY`.
- **`mistral`** — Mistral's API. Requires `MISTRAL_API_KEY` (`MISTRAL_API_BASE_URL` to use another endpoint).
- **`ollama`** — fully local generation via an [Ollama](https://ollama.com) server. No API key, no data leaves the machine. Ask only: the ontology agents need tool calling, offered with Scaleway and Mistral models.

```dotenv
# .env — local generation
LLM_PROVIDER=ollama
OLLAMA_HOST=http://localhost:11434   # default; override if Ollama runs elsewhere
# OLLAMA_MODELS=qwen2.5:7b           # optional fallback list if the server can't be queried
```

With **Scaleway** and **Mistral**, an answer is capped at `CHAT_MAX_TOKENS` tokens (default 8192) — also each reply of the ontology editing agent (see *Editing an ontology in a chat* in [ONTOLOGY.md](ONTOLOGY.md)). Reasoning models (GLM, Kimi, gpt-oss) count their hidden reasoning against that budget — raise it in `.env` if answers come back truncated. Only the final answer is shown, with either backend: reasoning returned in a separate field is logged at `DEBUG` level, and inline `<think>…</think>` blocks (DeepSeek-R1, Qwen3… on Ollama) are stripped.

When **Ollama** is selected, the model dropdown is populated automatically from the models installed on the server (`ollama list`). Pull at least one first, e.g. `ollama pull qwen2.5:7b`, and make sure the server is running (`ollama serve`).

**Google Drive and SharePoint**: their connectors (`cogmaps/connectors/`) are not offered in the web interface for now: ingestion is by upload. The `SHAREPOINT_*` variables are only needed once they are back.

## Step 4: Launch Qdrant and Oxigraph (Docker)

`QDRANT_API_KEY` must already be set in `.env` (Step 3) — Qdrant refuses to start without it. The application expects Qdrant to be accessible at `localhost:6333`. Launch it using the provided Docker Compose file:

```bash
docker compose up -d
```

(With the legacy standalone binary, the command is `docker-compose up -d`.) Useful follow-ups: `docker compose ps`, `docker compose logs -f qdrant`, and `docker compose down` to stop the containers — data stays in the named volumes.

This starts both `qdrant` and `oxigraph` (the RDF triplestore behind the ontologies, bound to `127.0.0.1:7878`; override its URL with `OXIGRAPH_URL` in `.env`) in the background. Vectors are stored persistently in the named Docker volume `qdrant_storage` (declared in `docker-compose.yml`) — not a plain folder in the repo. To back it up:

```bash
docker run --rm -v qdrant_storage:/data:ro -v "$(pwd)":/backup \
  alpine tar czf /backup/qdrant_storage_$(date +%F).tar.gz -C /data .
```

`docker-compose.yml` raises Qdrant's open-file limit (`ulimits.nofile`) to 65535: with Docker's default soft limit of 1024, Qdrant fails ingestion and ontology writes with `Too many open files (os error 24)` once a few collections exist. After changing it, recreate the container with `docker compose up -d qdrant` (a plain restart keeps the old limit).

### Ontology tools: OLAF and the LLM

OLAF is installed as a regular Python dependency (`pip install -e .` pulls it
from `git+https://github.com/merlin-intelligence/olaf.git`, pinned to a
commit); there is no OLAF server to run. Its embedding model (ONNX, ~1.1 GB)
is downloaded into `~/.cache/fastembed` on the first build (override with
`FASTEMBED_CACHE_PATH`). The ontology agents need `SCALEWAY_API_KEY` or `MISTRAL_API_KEY`.

- **Model** — the agents call their model through `litellm` (Scaleway's native
  `scaleway/` provider, or `mistral/…` for Mistral). Choices are
  `ONTOLOGY_TOOLCALL_MODELS` in `cogmaps/config.py` — note Scaleway's model ids
  are bare (no `org/` prefix, unlike some other providers). Scaleway's catalog changes over time, so a
  model that used to work can start failing with a 422 (`MODEL NOT FOUND` —
  renamed/removed from the catalog) or 403 (no access). Verify what's
  actually available before changing the list:
  ```bash
  curl -s https://api.scaleway.ai/v1/models \
    -H "Authorization: Bearer $SCALEWAY_API_KEY" | jq -r '.data[].id'
  ```
  Ollama is not supported by the ontology agents (no tool-calling wiring for
  it today).
- **Updating OLAF** — the dependency is pinned to a commit
  (`olaf.git@<sha>` in `pyproject.toml` and `requirements.txt`; the Explore
  ontology search agent needs at least the commit that added the
  `sparql_query` tool). To move to a newer OLAF, bump the sha in both files,
  then force the reinstall — `pip install -e .` alone won't replace an
  already-installed git dependency:
  ```bash
  pip install --upgrade --force-reinstall --no-deps \
    "olaf @ git+https://github.com/merlin-intelligence/olaf.git@<sha>"
  ```
  `--no-deps` avoids pip re-resolving `mcp` back to an incompatible version —
  so install any dependency the new OLAF added yourself (the reasoner's
  `owlready2`, which ships the Pellet jars: `pip install "owlready2>=0.46"`).
- **`mcp` version pin** — OLAF's `server.py` uses the pre-2.0 low-level
  `Server` API (`@server.list_tools()`/`@server.call_tool()` decorators,
  removed in `mcp` 2.0). OLAF's own `pyproject.toml` only requires
  `mcp>=1.0.0` with no upper bound, so an unpinned install can resolve an
  incompatible `mcp` 2.x and crash with
  `AttributeError: 'Server' object has no attribute 'list_tools'`. CogMaps
  pins `mcp<2.0.0` in its own `pyproject.toml`/`requirements.txt` as a
  workaround — the real fix belongs in OLAF's own dependency pin.

## Step 5: Run the Application

Build the web interface once (and again after each update), then start the app:

```bash
cd frontend && npm ci && npm run build && cd ..   # Node 22.12+ (24 recommended)
python -m cogmaps.api                             # http://127.0.0.1:8000
```

`COGMAPS_HOST` and `COGMAPS_PORT` change the address (default `127.0.0.1:8000`).
The session cookie is `Secure` by default, so browsers only keep it over HTTPS:
on your own machine, without HTTPS, set `COGMAPS_COOKIE_SECURE=0`, or
`COGMAPS_DEV=1` for development (it also signs you in as an admin guest).
The API documentation is at `/api/docs`.

The sections of the web interface:

| Path | Section | Purpose |
|---|---|---|
| `/corpus/enrich`    | Enrich corpus    | Build / extend a corpus from uploaded files |
| `/corpus/analyse`   | Analyse corpus   | Inventory, sizes, wordcloud, embedding-based topic clustering (TF-IDF labels), pairwise semantic similarity |
| `/ask`              | Ask              | Hybrid RAG question answering against a selected collection, streamed as it is written |
| `/graphs`           | Explore graphs   | Subgraph view (Spectral Attention / Semantic Bridge / Supported Diversity nodes) |
| `/ontology/explore` | Explore ontology | Ask questions over an ontology (search agent + subgraph + source chunks), browse it graphically, run read-only SPARQL queries |
| `/ontology/build`   | Build ontology   | Construct an OWL/RDFS ontology from selected documents via OLAF + Oxigraph, run reasoning and restore backups, merge two ontologies, or edit a copy of one in a chat with an agent (proposals validated by the user) |
| `/manage`           | Manage           | List documents by name, filter them by ingestion date and delete them; delete ontologies or a whole collection; load and delete seed ontologies (admins) |

### Collection visibility

CogMaps supports two collection types with different visibility rules:

| Type | Qdrant name | Who can see it | Who can write/delete |
|---|---|---|---|
| **Private** | `<user>_<name>` | Owner only | Owner only |
| **Public** | `public_<name>` | All authenticated users | Admins only |

**Creating a public collection**: log in as an admin, go to Enrich corpus, choose **New collection**, and tick **Public: visible to every user** before ingesting. The checkbox is only shown to admins.

**Reading a public collection**: any authenticated user can select it on every page. Collection pickers list it under **Public**, after the user's own collections.

**Deleting a public collection**: only admins can delete public collections, from Manage. Regular users see a read-only view for public collections.

### CLI ingestion (no UI)

```bash
cogmaps-ingest directories.txt my_collection --device cpu
```

## Step 6: Deploy on a server

The app runs as one process (one worker: sessions, job queues and the embedding
model live in it) listening on localhost, with nginx in front for HTTPS.

1. **Build the web interface** on the server (`cd frontend && npm ci && npm run build`),
   after each `git pull`. CI builds it on every push, so a green run means it builds.
2. **Service**: copy [`deploy/cogmaps-web.service.template`](../deploy/cogmaps-web.service.template)
   to `/etc/systemd/system/cogmaps-web.service`, fill in the user, group and paths, then
   `sudo systemctl daemon-reload && sudo systemctl enable --now cogmaps-web`.
3. **nginx**: start from [`deploy/nginx-cogmaps.conf.example`](../deploy/nginx-cogmaps.conf.example)
   (server name, certificates). It allows uploads of `MAX_UPLOAD_MB` (default 500),
   waits up to 10 minutes for long requests and passes streamed answers through
   unbuffered. Check with `sudo nginx -t`, then `sudo systemctl reload nginx`.
4. **Updates**: `git pull`, `pip install -e .`, rebuild the front end, then
   `sudo systemctl restart cogmaps-web`. Jobs running at that moment (ingestions,
   builds) are marked failed and must be restarted.

**Coming from the Streamlit version.** Stop and disable the old service first
(`sudo systemctl disable --now cogmaps`, then delete
`/etc/systemd/system/cogmaps.service`), and close port 8501 if it was open.
Data, accounts and `.env` are unchanged; secrets still in `.streamlit/secrets.toml`
keep working for now but are better moved to `.env`. Every user signs in again.

## Performance and memory

CogMaps is designed to run on resource-constrained environments (e.g., 4GB RAM VMs).

### 1. Memory Management
- **Shared Model Cache**: The SentenceTransformer is loaded once on first use (see `get_embedder()` in `cogmaps/services/resources.py`) and kept resident in the server process. The same ~300 MB instance is reused across **all sessions and all users** for search, analysis, **and background ingestion jobs** — no per-request reload, no per-job copy, so a running ingestion never doubles GPU/CPU memory usage against a concurrent chat session. Concurrent calls into the shared instance are serialized internally (a `threading.Lock` around `encode*`), so ingestion and chat queue up rather than racing. The cache is released only when the process exits (e.g. `systemctl restart cogmaps-web`).
- **Ontology builds and searches**: each Build ontology job, each message of the editing chat, and each question asked on Explore ontology, runs OLAF in its own subprocess, which loads a second copy of the embedding model (ONNX, ~1.1 GB) for its duration — budget for it on small VMs.
- **CLI Ingestion**: The `cogmaps-ingest` CLI is a separate, single-run process and still uses its own scoped `EmbeddingModel` (loaded at start, released at exit via `with EmbeddingModel(...)`) — there's no long-lived cache to share outside the server process.
- **CPU-First**: By default, the app uses CPU-only PyTorch to ensure stability and avoid GPU-related memory overhead on low-end systems. CUDA / MPS are auto-detected when available.

### 2. Swap File Recommendation (Linux)
If running on a system with 4GB RAM or less, it is highly recommended to configure a swap file to absorb the cold-start spike (model download + load) and prevent OOM (Out Of Memory) crashes during embedding. Note that once the model is loaded, it stays resident — peak memory is reached on first request, not steadily during use.

```bash
sudo fallocate -l 3.3G /swapfile
sudo chmod 600 /swapfile
sudo mkswap /swapfile
sudo swapon /swapfile
# To make it permanent, add '/swapfile none swap sw 0 0' to /etc/fstab
```

### 3. Async Ingestion & Job Persistence

Ingestion jobs are decoupled from the web requests via `cogmaps/jobs/`:

| Component | File | Role |
|---|---|---|
| `JobStore` | `cogmaps/jobs/store.py` | SQLite (WAL) — persists job status, progress, and logs |
| `JobRunner` | `cogmaps/jobs/runner.py` | Daemon thread — processes one job at a time, survives browser disconnections |

**Job lifecycle**: `pending` → `running` → `done` / `failed`. On server restart, any job left in `running` or `pending` is automatically marked `failed` so it does not hang indefinitely.

**Reconnect**: if a user closes the tab mid-ingestion and returns, the page picks up the running job of the selected collection again. The log is streamed incrementally (by SQLite `rowid`) so no lines are lost.

**Job files**: each job gets a dedicated input file at `user_data/<user>/jobs/<job_id>.txt`, cleaned up by the runner after completion.

### 4. Smart Resume Feature
The ingestion pipeline tracks processed files by storing their filenames as metadata in Qdrant.
- When files are ingested again into the same collection, CogMaps automatically skips those already indexed.
- Google Drive / SharePoint syncs (when these connectors are back in the interface) are downloaded to a scratch directory under `downloaded_corpus/<user>/<collection>/` before ingestion. **This is not a persistent cache** — once a job finishes successfully, the downloaded copy is deleted so cloud documents don't linger in cleartext on the server disk. It's only kept around when a job fails (so you can retry without re-downloading); delete it manually once you're done retrying.

## Logging

CogMaps uses Python's standard `logging` module, configured centrally in `cogmaps/logging_config.py`. `setup_logging()` is called automatically when the package is imported (via `cogmaps/__init__.py`) — no manual setup is needed.

**Log format**

```
2025-01-15T14:32:01  INFO      cogmaps.rag.llm_clients  Building LLM client: provider=ollama model=qwen2.5:7b
```

`timestamp  LEVEL     module_name  message`

**Log destinations**

| Run mode | Where logs go |
|---|---|
| `python -m cogmaps.api` (dev) | stderr (terminal) |
| systemd service (`cogmaps-web.service`) | `cogmaps-web.log` in the working directory |

When running as a systemd service, both stdout and stderr are appended to the log file:

```bash
# Follow live
tail -f /path/to/cog-maps/cogmaps-web.log

# Or via journalctl if StandardOutput/StandardError redirect to the journal instead
journalctl -u cogmaps-web -f
```

**Log levels**

| Level | What it covers |
|---|---|
| `INFO` | LLM client construction, chat calls (model + first 80 characters of the prompt), ingestion pipeline steps |
| `DEBUG` | Ollama model list, response lengths, detailed client init |
| `WARNING` | Ollama server unreachable, recoverable issues |
| `ERROR` | API errors, unexpected response formats (logged before the exception is raised) |

Chatty third-party libraries (`transformers`, `sentence_transformers`, `httpx`, `urllib3`, etc.) are clamped to `WARNING` by default to keep the logs readable.

**Changing the log level**

`setup_logging()` accepts a `level` argument. To enable `DEBUG` output, call it manually before importing other modules, or patch `cogmaps/__init__.py`:

```python
from cogmaps.logging_config import setup_logging
import logging
setup_logging(level=logging.DEBUG)
```