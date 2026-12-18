# Architecture & Installation Guide

## System Architecture

*   **Web app**: FastAPI API (`cogmaps/api/`, under `/api`) serving a React + TypeScript front end (`frontend/`, built into `frontend/dist`).
*   **Vector Database**: Qdrant (Running locally via Docker)
*   **Embeddings**: SentenceTransformers (`intfloat/multilingual-e5-base`, 768-dim, multilingual). E5 `query:` / `passage:` prefixes are applied automatically by the wrapper in `cogmaps/core/embeddings.py`. Runs locally on CPU/CUDA/MPS, and is cached process-wide (single instance shared across all sessions and users).
*   **LLM Provider**: Two interchangeable backends, picked in the header of the pages that use one — **Scaleway** (Llama, Kimi, OSS models via REST API, requires `SCALEWAY_API_KEY`) or **Ollama** (fully local, no API key, no data leaves the machine)
*   **Processing**: ChunkNorris (parses PDF/DOCX/XLSX/CSV/MD to markdown and chunks every format uniformly), MarkItDown (PowerPoint → markdown), NLTK (Key Concept Extraction & stopwords), SciPy/NumPy (Graph Mathematics), scikit-learn (KMeans, PCA, TF-IDF for corpus analysis), wordcloud (visual term frequency)
*   **Async Ingestion**: jobs run in a daemon thread decoupled from the browser session (`cogmaps/jobs/`). State is persisted in `user_data/jobs.db` (SQLite, WAL mode) so the UI can reconnect to a running job after a tab closure or network interruption.
*   **Multi-User**: per-user authentication with role support (regular users and admins). Collections are either **private** (namespaced `<user>_<collection>`, visible only to the owner) or **public** (namespaced `public_<collection>`, visible to all authenticated users, writable by admins only). Per-user OAuth token storage under `user_data/<user>/`.

---

## Prerequisites

1.  **Python 3.10+** installed.
2.  **Docker** and the **Docker Compose** plugin installed (for Qdrant and Oxigraph). On WSL2, Docker Engine installed directly in the Linux distribution works as well as Docker Desktop.
3.  **Java 11+ runtime** (Optional, for the ontology reasoner on Build ontology). OLAF runs the Pellet OWL reasoner as a Java subprocess — e.g. `sudo apt install default-jre-headless`. Without it, reasoning still runs the SPARQL integrity checks, but not the OWL consistency/satisfiability checks.
4.  **Tesseract OCR** (Optional, but recommended for processing scanned PDFs). OCR runs through ChunkNorris/PyMuPDF's integrated Tesseract — install the system Tesseract package and point `TESSDATA_PREFIX` at its `*.traineddata` files; no extra Python packages are required.

---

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

Eigenmind relies on external APIs for LLM generation and cloud ingestion, and Qdrant itself requires an API key (set below) before it can be started in Step 4. App-level secrets are read from environment variables, which a `.env` file at the project root provides.

### `.env` file

Copy the template and fill in your values:

```bash
cp .env.example .env
```

```dotenv
# .env
SCALEWAY_API_KEY=your_scaleway_api_key_here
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
# Optional: domain discovery on Build ontology (see Step 4)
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

> **Migration from v1**: if your `users.json` is a flat `{"user": "hash"}` format, the app migrates it automatically in memory on the first read. The file on disk is rewritten to v2 format the next time any user changes their password. You can also convert it manually by wrapping it in `{"admins": [], "users": {...}}`.
>
> **Legacy unsalted SHA-256 hashes**: password hashing uses salted PBKDF2 (`pbkdf2$<iterations>$<salt>$<hash>`). Plain `sha256(password).hexdigest()` hashes still verify correctly and are transparently upgraded to the new format the next time that user logs in successfully — no manual migration needed.

### Rate limiting and sessions

Failed logins are throttled per username (5 attempts / 5 minutes, in-memory — resets on restart). A session is signed out automatically after 8 hours of inactivity, or manually via **Sign out** in the account menu.

### Choosing the LLM backend for Ask

The Ask page can answer through either backend, picked in the page header. `LLM_PROVIDER` only sets which one is selected by default on startup:

- **`scaleway`** (default) — cloud generation via the Scaleway Generative APIs. Requires `SCALEWAY_API_KEY`.
- **`ollama`** — fully local generation via an [Ollama](https://ollama.com) server. No API key, no data leaves the machine.

```dotenv
# .env — local generation
LLM_PROVIDER=ollama
OLLAMA_HOST=http://localhost:11434   # default; override if Ollama runs elsewhere
# OLLAMA_MODELS=qwen2.5:7b           # optional fallback list if the server can't be queried
```

With **Scaleway**, an answer is capped at `CHAT_MAX_TOKENS` tokens (default 8192) — also each reply of the ontology editing agent (see *Editing an ontology in a chat*). Reasoning models (GLM, Kimi, gpt-oss) count their hidden reasoning against that budget — raise it in `.env` if answers come back truncated. Only the final answer is shown, with either backend: reasoning returned in a separate field is logged at `DEBUG` level, and inline `<think>…</think>` blocks (DeepSeek-R1, Qwen3… on Ollama) are stripped.

When **Ollama** is selected, the model dropdown is populated automatically from the models installed on the server (`ollama list`). Pull at least one first, e.g. `ollama pull qwen2.5:7b`, and make sure the server is running (`ollama serve`).

*Google Drive and SharePoint*: their connectors (`cogmaps/connectors/`) are not offered in the web interface for now: ingestion is by upload. The `SHAREPOINT_*` variables are only needed once they are back.

## Step 4: Launch Qdrant Vector DB (Docker)

`QDRANT_API_KEY` must already be set in `.env` (Step 3) — Qdrant refuses to start without it. The application expects Qdrant to be accessible at `localhost:6333`. Launch it using the provided Docker Compose file:

```bash
docker compose up -d
```

(With the legacy standalone binary, the command is `docker-compose up -d`.) Useful follow-ups: `docker compose ps`, `docker compose logs -f qdrant`, and `docker compose down` to stop the containers — data stays in the named volumes.

This starts both `qdrant` and `oxigraph` (the RDF triplestore behind Build ontology, see below) in the background. Vectors are stored persistently in the named Docker volume `qdrant_storage` (declared in `docker-compose.yml`) — not a plain folder in the repo. To back it up:

```bash
docker run --rm -v qdrant_storage:/data:ro -v "$(pwd)":/backup \
  alpine tar czf /backup/qdrant_storage_$(date +%F).tar.gz -C /data .
```

`docker-compose.yml` raises Qdrant's open-file limit (`ulimits.nofile`) to 65535: with Docker's default soft limit of 1024, Qdrant fails ingestion and ontology writes with `Too many open files (os error 24)` once a few collections exist. After changing it, recreate the container with `docker compose up -d qdrant` (a plain restart keeps the old limit).

### Build ontology — Oxigraph + OLAF

This page builds OWL/RDFS ontologies from a corpus already in Qdrant, using
[OLAF](https://github.com/merlin-intelligence/olaf) (an MCP server exposing
ontology-CRUD tools) driven by a tool-calling LLM agent.

- **Oxigraph** — the RDF triplestore that stores the ontology triples. Runs
  as the `oxigraph` service in `docker-compose.yml` (started by `docker compose up -d`
  above), bound to `127.0.0.1:7878`. Override its URL with `OXIGRAPH_URL` in `.env`.
- **OLAF** — installed as a regular Python dependency (`pip install -e .`
  pulls it from `git+https://github.com/merlin-intelligence/olaf.git`, pinned
  to a commit). There is no standalone OLAF server to run:
  `cogmaps.ontology.runner.OntologyJobRunner` spawns a fresh OLAF **stdio
  subprocess per build job** (and one per question on Explore ontology), with a `config.toml`
  generated on the fly (Qdrant collection, field mapping, Oxigraph URL,
  ontology id derived from the collection name — see below).
- **Several ontologies per collection** — the **Ontology** selector at the top
  of the page picks one of the collection's ontologies, or **New ontology…**
  to name another one. The page's tabs then act on it: **Build**, **Reasoning**
  (once it has content), **Merge** and **Copy & edit** (**Edit** on a copy). The default ontology's id is the sanitized collection
  name (`sanitize_ontology_id`), a named one's `{default id}__{sanitized name}`
  (`cogmaps.ontology.olaf_config.ontology_id_for`) — derived from the
  collection, so it stays within the collection's ownership boundary. Each
  ontology has its own Oxigraph graph (`urn:olaf:{id}`), semantic index,
  chunk progress, cached `.ttl` (`user_data/ontology/<collection>.ttl` for the
  default ontology, `<id>.ttl` for the others), reasoning backups and job
  history: the seeds and domain-guidance mode a build defaults to come from
  that ontology's last build. The domain blueprint and hand-written
  guidelines stay per collection, shared by its ontologies. The list is the
  collection's graphs in Oxigraph plus the ontologies of its jobs (a build
  not exported yet).
- **Semantic index** — OLAF embeds every class, individual and property it
  creates (into the `olaf_index_{id}` Qdrant collection), and every entity of
  a seed ontology (into `olaf_index_seed_{seed_id}`), for semantic search and
  deduplication, using **fastembed**. CogMaps makes it use the same model as
  the corpus, `intfloat/multilingual-e5-base`, even though that model is not
  in fastembed's catalog: the subprocess is started as
  `python -m cogmaps.ontology.olaf_launcher` rather than the `olaf` console
  script, and the launcher registers the model's ONNX export
  (`onnx/model.onnx` in its Hugging Face repo, mean pooling + normalization)
  with `TextEmbedding.add_custom_model` before handing over to OLAF. The
  first build downloads that export (~1.1 GB) into `~/.cache/fastembed`
  (override with `FASTEMBED_CACHE_PATH`; fastembed's own default, under
  `/tmp`, would be wiped on reboot), and each build process holds its own copy of the model in
  memory — it can't share the web app's one. OLAF only embeds a
  concept when it *creates* it: concepts created while embedding was broken
  (e.g. before this launcher existed) stay unindexed, and re-running the
  build won't fix them — delete the ontology from Manage and rebuild.
  Ontologies built by an older OLAF have an `olaf_concepts_{id}` collection
  (classes only) instead: before a build, a reasoning run or a question,
  `cogmaps.ontology.seeds.ensure_ontology_index` rebuilds the missing
  `olaf_index_{id}` from Oxigraph (`olaf reindex <id>`) and deletes the old
  collection.
- **Qdrant authentication** — CogMaps' Qdrant requires `QDRANT_API_KEY`
  (Step 3), which [OLAF](https://github.com/merlin-intelligence/olaf)
  supports via `[qdrant].api_key` in `config.toml` (or the `QDRANT_API_KEY`
  env var directly) — `cogmaps.ontology.olaf_config` writes it into the
  generated `config.toml` for every job/cleanup subprocess.
- **`mcp` version pin** — OLAF's `server.py` uses the pre-2.0 low-level
  `Server` API (`@server.list_tools()`/`@server.call_tool()` decorators,
  removed in `mcp` 2.0). OLAF's own `pyproject.toml` only requires
  `mcp>=1.0.0` with no upper bound, so an unpinned install can resolve an
  incompatible `mcp` 2.x and crash with
  `AttributeError: 'Server' object has no attribute 'list_tools'`. CogMaps
  pins `mcp<2.0.0` in its own `pyproject.toml`/`requirements.txt` as a
  workaround — the real fix belongs in OLAF's own dependency pin.
- **Updating OLAF** — the dependency is pinned to a commit
  (`olaf.git@<sha>` in `pyproject.toml` and `requirements.txt`; the Ontology
  Explorer's search agent needs at least the commit that added the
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
- **Model** — the agent loop calls Scaleway through `litellm`'s native
  `scaleway/` provider (`model="scaleway/<name>"` + `api_key`, no `api_base`
  needed — litellm already knows Scaleway's endpoint), so `SCALEWAY_API_KEY`
  (Step 3) is required. Choices are `ONTOLOGY_TOOLCALL_MODELS` in
  `cogmaps/config.py` — note Scaleway's model ids are bare (no `org/` prefix,
  unlike some other providers). Scaleway's catalog changes over time, so a
  model that used to work can start failing with a 422 (`MODEL NOT FOUND` —
  renamed/removed from the catalog) or 403 (no access). Verify what's
  actually available before changing the list:
  ```bash
  curl -s https://api.scaleway.ai/v1/models \
    -H "Authorization: Bearer $SCALEWAY_API_KEY" | jq -r '.data[].id'
  ```
  Ollama is not supported for this page (no function-calling wiring for it
  today).
- **Provenance** — `concept_create`/`individual_create` can record which
  chunk a concept came from (`source_chunk_id` → an
  `<uri> <urn:olaf:extractedFrom> <urn:olaf:chunk:{id}>` triple), surfaced in
  the graph view's node tooltips (`cogmaps.ontology.graph`). Known upstream
  gaps as of this writing: that link is only ever written at *first*
  creation (calling `concept_create` again on an existing URI — the
  dedup/reuse path — is a no-op, so a chunk that merely confirms an existing
  concept never gets recorded as an additional source), and `property_create`
  / `relation_add` have no provenance parameter at all.
- **Chunk status in Qdrant** — OLAF tracks each ontology's progress through
  `olaf_status_{ontology_id}` / `olaf_processed_at_{ontology_id}` payload
  fields on each chunk, written when a chunk is marked processed (a chunk
  without them is pending), so the ontologies of a collection each go through
  every chunk. **A build does write to the source Qdrant collection** — these
  payload fields only, never the text or vectors. Ontologies built before
  OLAF tracked progress per ontology used shared `olaf_status` /
  `olaf_processed_at` fields: the first build after the upgrade
  (`cogmaps.ontology.runner.migrate_shared_chunk_status`) marks those chunks
  processed for the collection's default ontology — the only one that could
  have written them — and removes the shared fields.
- **When the agent stops** — the model saying it is done is not enough: the
  loop only ends once OLAF's `chunk_list` confirms no selected chunk is still
  pending. Otherwise the agent is nudged to continue, up to
  `MAX_CONSECUTIVE_NUDGES` (3) times in a row, then the job stops and the log
  lists the documents with pending chunks. **Re-launching the build resumes
  where it stopped** — processed chunks are skipped. The 150-iteration cap
  (`MAX_ITERATIONS`) still applies.
- **Provider rate limits** — Scaleway's quotas are per minute (requests and
  tokens), and a long build hits them. LLM requests go through
  `cogmaps.core.llm_impacts.completion_with_retry` (or
  `acompletion_with_retry` in the async agents), which retries under a
  `RetryPolicy`: `BACKGROUND_RETRY` for builds, reasoning runs and domain
  discovery — on HTTP 429 it waits 15, 30, then 60 s (or the provider's
  `Retry-After`), up to 6 times; a timeout is retried once with a doubled
  timeout; connection errors and 5xx twice after 10 s — and
  `INTERACTIVE_RETRY` (about half a minute) when someone waits on a page.
  Only then does the job fail — re-launching it resumes where it stopped.
- **Context size** — the whole conversation is sent with every LLM call, and
  Scaleway's quota counts tokens per minute, so the build keeps it small:
  - *one batch at a time* — when the agent reads a new batch of chunks
    (`chunk_read_batch`), the previous batch's messages are dropped and
    replaced by a short progress note; what was extracted is in the ontology,
    found again with `concept_search`. The setup turns (state, seeds) stay, with
    their large results cut down to a short preview.
  - *compaction* — before the first batch, tool results older than the 12 most
    recent are cut down to a preview once they exceed 1,500 characters.
  - *a cap on tool results* — 40,000 characters (an export with the seeds once
    overflowed the model's context). Exports are persisted whole; only what the
    LLM reads is cut.
  - *grouped tool calls* — the prompt asks for all independent calls (searches,
    creations, relations, `chunk_mark_processed`) in one response, so a batch
    takes a few round trips instead of one per call.

  Tunables live at the top of `cogmaps/ontology/agent.py`.
- **Tools** — the build agent only sees the OLAF tools its workflow uses
  (`BUILD_TOOLS` in `cogmaps/ontology/agent.py`), since their schemas are sent
  with every call too; calls to any other tool are refused. In particular,
  `ontology_check`, `ontology_infer` and `entity_delete` belong to the reasoning
  job (below), `chunk_collection_switch` is left out because the collection
  is fixed by the job's `config.toml`, and `seed_load` / `seed_select` because
  seeds are loaded from Manage and selected on this page.
  `seed_reuse`, `seed_term_get` and `property_semantic_search`
  (`SEED_TOOLS`) are added only when seeds are selected for the build.
- **Seed ontologies** — the **seed ontologies to reuse** field selects, among
  the seeds loaded in Oxigraph, those the agent may reuse terms from (default:
  the seeds of the ontology's last build; stored in the job's
  `options["seed_ids"]`). Before the loop, the agent restricts its OLAF
  session to them (`seed_select` — also with none selected, since OLAF's
  default is every seed in the store; a seed deleted since is skipped with a
  warning). Then, as in OLAF's
  [`olaf_building_agent`](https://github.com/merlin-intelligence/olaf/tree/main/demos/olaf_building_agent):
  its four searches (`concept_search`, `concept_semantic_search`,
  `property_search`, `property_semantic_search`) always get
  `include_seeds=true`; the system prompt gets OLAF's seed reuse rules
  (same meaning → `seed_reuse` and the seed URI, narrower → a local subclass
  of it, `seed_term_get` and the is-a test before linking, named entities as
  individuals of seed classes) instead of exporting the seeds in full; and
  the first user message — part of the setup, kept across batches — lists
  the seeds' general classes (those with at least 2 subclasses — candidate
  parents). Without any seed, the prompt has no seed rules. The reasoning job
  reuses the seeds of the last build.
- **Export** — intermediate `ontology_export` calls only overwrite the cached
  `.ttl` when they exclude seeds and actually declare at least one class,
  property or individual (checked by parsing the Turtle with `rdflib`). At the
  end of every job a final export (seeds excluded) is guaranteed: if OLAF's
  export fails or comes back empty, the named graph is read straight from
  Oxigraph instead. The graph view never draws OWL/RDF/RDFS vocabulary terms
  (`owl:Thing`, `rdfs:Resource`…) as nodes.

#### Reasoning (curation & inference)

Once an ontology has content, the **Reasoning** tab of Build ontology
launches a background job (same runner, store and log view as builds — the
`ontology_jobs.job_type` column tells them apart) running
`cogmaps.ontology.reasoning_agent`, ported from OLAF's
[`olaf_reasoning_agent`](https://github.com/merlin-intelligence/olaf/tree/main/demos/olaf_reasoning_agent)
demo (prompts copied in `cogmaps.ontology.reasoning_prompts`). The code drives
the run; a Scaleway tool-calling LLM only decides and applies the changes, one
fresh conversation per task, with the context the code gathers itself (axioms
at stake, entities with definitions, ancestors and restrictions, source chunk
texts). Each step can be turned off on the page:

1. **Merge duplicates** — pairs of classes whose OLAF concept embeddings are
   ≥ 0.9 similar are reviewed: `concept_merge` or keep. Skipped (with a log
   line) when OLAF's semantic index is unavailable.
2. **Repair** — OLAF's `ontology_check` runs the Pellet OWL reasoner
   (inconsistency, unsatisfiable classes, each with its explanation) and
   closed-world SPARQL checks (subclass cycles, domain/range violations,
   untyped individuals, property kind mismatches, unknown vocabulary terms such
   as `rdfs:subClassof`); `ontology_orphans` lists isolated entities
   (**also connect orphans** — connected only when the text says explicitly
   what they are). Problems go 5 at a time to the LLM, which fixes them with
   `relation_delete`/`relation_add`, `property_update`, `concept_update`,
   `concept_merge`, `restriction_delete` or `entity_delete`; the check runs
   again, up to **max rounds** (default 3), until nothing is left or nothing
   changed.
3. **Declare disjoint classes** (once consistent) — groups of sibling classes
   are reviewed, and pairs that can never share an instance are declared
   with `disjoint_add`. Disjointness is what lets the reasoner find
   contradictions. The check runs again; a disjointness declared by the run
   that shows up in an explanation is flagged (⚠) to the LLM as the likely
   wrong axiom, with the triple to undo it.
4. **Materialize inferences** (once consistent) — `ontology_infer` lists what
   the ontology entails but does not assert (indirect superclasses, inherited
   types, consequences of domains/ranges/equivalences…), each with why it
   holds. With **review inferences first**, the LLM judges the axioms behind
   each one — an absurd inference reveals a wrong axiom, which it deletes —
   and the check runs again. The inferences are then written into the
   ontology, each marked `<urn:olaf:inferredBy> "pellet"` on its reification
   node, with no source chunk, replacing those of an earlier run.
   `ontology_check` ignores them; Explore ontology draws them dotted
   (**inferred** filter); the Explore ontology search agent says
   when an answer rests on one.

The job's result shows the changes applied, duplicate candidates, disjoint
pairs declared, inferences materialized, and the problem counts of every check.

- **Java** — Pellet needs a Java 11+ runtime on the machine running
  the app (Prerequisites). Without it the reasoner reports an error, only
  the SPARQL checks run (no inconsistency/unsatisfiability, no inference), and
  the page says so. The build agent also declares disjointness while
  extracting (`disjoint_add` in `cogmaps.ontology.prompts`), when the chunks
  at hand make it clear; the reasoning step reviews all sibling classes.
- **Backups** — before its first change, a run saves the ontology graph as
  Turtle under `user_data/ontology/backups/<collection>/<date>-<time>.ttl`
  (`backups/<ontology id>/` for a collection's named ontologies).
  The **Backups** section of the Reasoning tab downloads one or restores it
  (an HTTP graph-store `PUT` replacing `urn:olaf:{ontology_id}` in Oxigraph).
  Restoring does not touch OLAF's semantic index (`olaf_index_{id}`).
  Every change is also logged with its full arguments. Backups are removed
  along with the ontology by Manage.
- **Concurrency** — builds and reasoning runs share the runner's single
  worker, so they never write to the same graph at once. While a job runs on
  an ontology, or a chat applies or undoes changes on it, no other job can
  start on it (the page says so; the API answers 409).

#### Merging two ontologies

The **Merge** tab merges the ontology chosen at the top with another one — of
any collection the user can see, e.g. one built from a different corpus — into
a new ontology of the current collection, named on the tab. The chosen ontology
is either **the reference** (kept as it is) or **merged into the other**. It is a `merge` job (same runner, store and log
view as builds) running `cogmaps.ontology.merging_agent`, ported from OLAF's
[`olaf_merging_agent`](https://github.com/merlin-intelligence/olaf/tree/main/demos/olaf_merging_agent)
demo (prompts copied in `cogmaps.ontology.merging_prompts`):

1. **Import** — both are copied into the new ontology with `ontology_import`
   (they are left unchanged). An entity of the other ontology whose name the
   reference already uses is renamed (`#Fund_<id>`), never merged silently.
2. **Match** — for each class, then property, then individual of the other
   ontology, the reference entities of the same kind with the same name or a
   semantic similarity ≥ 0.7 are its candidates.
3. **Decide** — the LLM judges 8 entities at a time, with their definitions,
   parents and source chunks (read from each ontology's collection):
   `equivalent`, `narrower`, `broader` or `none`, with a confidence.
4. **Merge** — decisions at or above **Minimum confidence** (default 0.7) are
   applied: `concept_merge` into the reference's entity, or an
   `rdfs:subClassOf` / `rdfs:subPropertyOf` link. Property correspondences are
   only applied when their domains and ranges fit.

The alignment (one row per correspondence, applied or not, between the source
URIs) is shown on the tab, downloadable, and saved as an SSSOM TSV,
`user_data/ontology/<ontology>.alignment.sssom.tsv`, removed with the ontology.
A merged ontology is not extended by builds (it has no progress through the
chunks of either source); its Merge tab shows the merge report instead, and the
reasoning — with the seeds of both sources — catches the remaining duplicates
and fixes what the merge brought to light.

#### Editing an ontology in a chat

The **Copy & edit** tab copies the ontology chosen at the top into a new one,
named on the tab — an `edit` job, `ontology_import`: every triple,
provenance included, re-indexed for semantic search; the source is unchanged —
then the copy is modified in a chat with `cogmaps.ontology.editing_agent`:

- The agent reads the ontology with OLAF's read tools, and the source chunks with
  `source_read` / `source_search`, which read Qdrant directly: a copied or merged
  ontology's chunks can be in other collections than its own
  (`runner.chunk_collections_for` follows copies and merges back to them).
- It cannot write: OLAF's write tools are offered as `propose_<tool>`, checked
  against OLAF's schema and recorded with a reason. The chat lists the proposals;
  the user ticks those to apply, or discards them all.
- Applied changes go through OLAF's own tools, which keep provenance and the
  semantic index in step (`concept_update` keeps the sources and re-indexes,
  `concept_merge` carries the sources over…). OLAF has no tool to change a
  relation in place, so `relation_replace` reads its source chunks
  (`relation_sources`), deletes it and adds the new one with the same chunks —
  the old one is put back if that fails. A new entity or relation gets the chunk
  the agent found for it, or none when nothing in the sources supports it.
- The ontology is backed up before each applied batch (with the reasoning's
  backups), and the last batch can be undone: the graph is restored and the
  semantic index rebuilt (`olaf reindex`). Applied changes are also written to
  the `edit` job's log.
- A turn is bounded: at most 20 LLM ↔ tool rounds; after 10 without any
  proposal the agent is told to propose from what it has read, and to propose
  about 10 changes at most per turn — a broad review goes on over several
  turns ("go on"). Each LLM reply is capped at `CHAT_MAX_TOKENS` (default 8192):
  reasoning models (GLM…) count their thinking against it, and on a broad
  request can use it all before writing anything. Such an empty reply is
  retried once ("answer now"); a second one shows an explicit message in the
  chat — make the request narrower, raise `CHAT_MAX_TOKENS`, or pick another
  model. Expect one to a few minutes per turn; the agent log shows the tool calls
  as they come.
- The conversation lives in the user's server session (at most 5 at once; a
  server restart starts new ones — the job log keeps what was applied). `concept_merge` clears the materialized
  inferences: run the reasoning again after merges.

#### Domain discovery (optional)

A *domain blueprint* tailors the build agent's system prompt to the corpus: an
inferred domain, its epistemological nature (empirical, deontic,
interdisciplinary…), and a list of *pillars* — taxonomical dimensions, each
with a target OWL parent class, 8–12 candidate concepts and typical relations.

- **Chosen per build** — in the **Build** tab, **Tailor the agent to the
  domain** is off by default (the domain-neutral prompt, no discovery call).
  Ticked, it offers two modes:
  - **Discovered by an LLM**: the collection's cached blueprint is used; if there is
    none, one is synthesized at launch. If synthesis fails, the build
    continues with the default prompt;
  - **Written by hand**: guidelines you write, injected into the prompt as
    is. Only saved text is used: with none saved, the build falls back to the
    default prompt.
- **Discovery** — `cogmaps.ontology.domain_discovery` samples one random
  chunk per document (up to 15 documents, 500 characters each) from Qdrant
  and asks a Scaleway model to synthesize the blueprint. The model is
  `DOMAIN_DISCOVERY_MODEL` (default `qwen3.8-27b`); `SCALEWAY_API_KEY`
  is required. Excerpts are random, so two discoveries on the same
  collection can differ.
- **Editing** — in **Discovered by an LLM** mode, run discovery (**Discover**,
  then **Discover again**, which asks for confirmation since it replaces the
  text and your edits). The page shows the inferred domain and its nature,
  when and from how many documents it was discovered (with a warning once the
  collection's document count has changed), and the guidelines generated from
  the pillars as markdown, editable freely: **Save** stores the edited text
  in the blueprint (`guidelines`), used instead of the generated one. In
  **Written by hand** mode, the editor starts from a template shaped like the
  generated guidelines (`cogmaps.ontology.domain_discovery.save_manual_guidelines`).
- **Storage** — blueprints are cached as one JSON file per collection under
  `DOMAIN_PROFILES_DIR` (default `user_data/ontology/domain_profiles/`), the
  hand-written guidelines next to them (`<default ontology id>.manual.md`), both
  shared by the collection's ontologies. It is removed along with the
  collection by the Manage cleanup actions below — not when a single
  ontology is deleted.

### Explore ontology

Read-only access to the ontologies already built. The **ontology** selector lists the ontologies in Oxigraph
(`urn:olaf:{ontology_id}`) of the collections the user can see (same
visibility rules as everywhere else) — labelled with the collection, plus
the ontology's name for a named one (`collection — v2`) — with three tabs:

- **Ask** — natural-language questions answered by a search agent
  (`cogmaps.ontology.search_agent`), ported from OLAF's
  [`olaf_searching_agent`](https://github.com/merlin-intelligence/olaf/tree/main/demos/olaf_searching_agent)
  demo; its system prompt (`cogmaps.ontology.search_prompts`) is copied
  verbatim from the demo. For each question:
  - an OLAF stdio subprocess is spawned with the same generated `config.toml`
    as a build job, and the agent only sees OLAF's **read-only** tools
    (`concept_search`, `concept_semantic_search`, `property_semantic_search`,
    `concept_get`, `seed_term_get`, `relation_search`, `chunk_read_batch`,
    `sparql_query`…) — any other tool
    call is refused. It locates the entities, explores around them, writes
    SPARQL when the question needs lists/counts/joins (fixing it when
    Oxigraph rejects it), reads the source chunks, and answers citing them as
    `[chunk <id>, doc <filename>]`. It may also search the seed graphs
    (`urn:olaf:seed:*`);
  - the model is picked from `ONTOLOGY_TOOLCALL_MODELS` (Scaleway, through
    `litellm` like the builds — `SCALEWAY_API_KEY` required); a question is
    capped at 20 LLM ↔ tool rounds, then the agent must answer with what it has;
  - the conversation (LLM message history) is kept in the user's server session
    (lost on a restart), one per ontology, so follow-up questions work; *new conversation* resets
    it. Old tool results are compacted like in a build, and a turn that fails
    midway is rolled back so the history stays usable;
  - under each answer, **evidence** shows: the part of the ontology the agent
    used — every class/individual/property URI it looked up or got back
    (whole-store tools such as `ontology_summary` excluded), cut out by
    `cogmaps.ontology.graph.extract_subgraph` with their direct neighbors
    (toggleable), the used entities drawn with a thick border; the source
    chunks — cited ones first (fetched from Qdrant if the agent cited
    without re-reading them), then the others it read; and the trace (SPARQL
    queries and tool calls).

  Only ontologies that already exist are offered: OLAF's startup bootstrap
  writes an empty `owl:Ontology` declaration into a missing graph. Expect
  roughly 1–2 minutes per question, ~45 s of which is OLAF loading its
  embedding model at startup.
- **Browse** — the whole ontology in the interactive explorer
  (`cogmaps.ontology.explorer_view`), downloadable as a page, plus its raw Turtle.
- **SPARQL** — a free-text SPARQL field (SELECT/ASK/CONSTRUCT/DESCRIBE)
  for ad-hoc queries. `cogmaps.ontology.oxigraph_client` talks straight to
  Oxigraph's SPARQL 1.1 HTTP `/query` endpoint (never `/update`).

Seed ontologies are managed on the Manage page (**Seeds**):

- the seed ontologies loaded in Oxigraph (`urn:olaf:seed:{id}`),
  with their triple count and how many entities their semantic index holds.
  Seeds are global — shared by every user's ontologies — so **only admins**
  can load one: from an uploaded file (Turtle, RDF/XML/OWL, N-Triples, N3,
  JSON-LD) or a URL, with an optional seed id (default: derived from the file
  name or URL, which must then be new; an existing id is replaced) and format
  (default: guessed). `cogmaps.ontology.seeds` runs OLAF's
  `olaf load-seed` CLI command through the launcher, which loads the graph
  and indexes it in Qdrant — a large seed (e.g. FIBO) takes minutes. The CLI
  is used rather than the `seed_load` MCP tool because it reads local files
  and accepts URLs on internal hosts (hence admin-only). A seed loaded
  without an index can be reindexed (`olaf index-seed <id>`). Seeds can be
  loaded before any ontology is built.

Note that SPARQL — typed in the SPARQL tab or written by the agent — is not scoped
to the user's collections: a query naming another graph can read it.

### Ontology cleanup (Manage)

`cogmaps.ontology.cleanup` adds three danger-zone actions to the Manage page,
each running OLAF's own CLI drop commands as a short-lived subprocess
(`cogmaps.ontology.olaf_cli`, same config-generation approach as a build job):

- **Delete entire collection** cascades to delete every ontology of that
  collection (`delete_ontologies_for_collection`: for each, the cleanup of
  *Delete ontology only* below) and its domain blueprint — a warning is shown
  before confirming. The blueprint is removed even when no ontology was ever
  built for the collection. The ontologies are those found in Oxigraph: if it
  is down, they are left behind. **This never goes the other way**: deleting
  an ontology alone never touches the Qdrant collection it was built from.
- **Delete ontology only** — pick one of the collection's ontologies: its
  Oxigraph graph, `olaf_index_{id}` Qdrant collection and chunk progress via
  `olaf drop <id> --collection <collection>` (only its `olaf_status_{id}`
  payload fields: an ontology rebuilt under the same name starts from every
  chunk), a legacy `olaf_concepts_{id}` collection, the cached `.ttl` export
  and the reasoning backups. The collection, its other ontologies and its
  domain blueprint are untouched.
- **Delete seed ontologies** (admin-only) — seeds are global, shared across
  every ontology in the store, so this section is independent of the
  collection selected above. Runs `olaf drop-seed <id>`, which also deletes
  the seed's `olaf_index_seed_{id}` collection. Ontologies keep the seed
  terms they reused (copied in by `seed_reuse`).

## Performance & Stability Optimizations

Eigenmind is optimized to run on resource-constrained environments (e.g., 4GB RAM VMs).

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
- When files are ingested again into the same collection, Eigenmind automatically skips those already indexed.
- Google Drive / SharePoint syncs (when these connectors are back in the interface) are downloaded to a scratch directory under `downloaded_corpus/<user>/<collection>/` before ingestion. **This is not a persistent cache** — once a job finishes successfully, the downloaded copy is deleted so cloud documents don't linger in cleartext on the server disk. It's only kept around when a job fails (so you can retry without re-downloading); delete it manually once you're done retrying.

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
| `/manage`           | Manage           | List documents by name, filter them by ingestion date and delete them; delete ontologies, seeds or a whole collection |

### Collection visibility

Eigenmind supports two collection types with different visibility rules:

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

---

## Logging

Eigenmind uses Python's standard `logging` module, configured centrally in `cogmaps/logging_config.py`. `setup_logging()` is called automatically when the package is imported (via `cogmaps/__init__.py`) — no manual setup is needed.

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
| `INFO` | LLM client construction, chat calls (model + truncated prompt), ingestion pipeline steps |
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