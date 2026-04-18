# AutomAI-Vectorless RAG for Deterministic Grounded Longitudinal Summarization

Research implementation for **grounded longitudinal summarization** of clinical case-note histories using **deterministic, vector-free retrieval** and **large language model** generation. The system targets **high-stakes** settings where **hallucination** (unsupported claims) and **misses** (omitted salient events) must be controlled, and where **auditability** matters more than opaque semantic similarity search.

**Research angle.** Retrieval does **not** use embedding indexes. A **salience pass** (rules, priority taxonomies, safeguarding signals, structured flags, recent-context windows) selects material **only from existing notes** before synthesis. A **data profile** encodes timeline coverage and a **dynamic word band**; **windowing** fits context to model limits; the generator runs once with **at most one length rewrite**; **sentence-to-row** alignment yields **grouped citations** for audit. Positioning aligns with **trustworthy, privacy-conscious, and ethically deployable** use of large language models on longitudinal clinical text.

**Stack.** [FastAPI](https://fastapi.tiangolo.com/) service, [Turso](https://turso.tech/) (libSQL) for structured storage, optional file upload path (e.g. encrypted spreadsheets or redacted CSV). Evaluation uses batch runs, a **standard rubric** (readability, understandability, factual credibility, citation quality), and optional plotting.

---

## Research contribution (at a glance)

| Theme | Mechanism in code |
|--------|-------------------|
| Vector-free retrieval | `app/core/evidence_retriever.py` (deterministic salience; no embeddings) |
| Coverage-aware prompting | `app/core/summary_data_profile.py`, `app/prompts/` |
| Context control | `app/services/summary_prompt_windowing.py`, `app/utils/windowing_defaults.py` |
| Grounding / audit trail | `app/core/narrative_evidence.py` (sentence-to-row grouped citations) |
| Evaluation | `evaluation/` (batch runs, LLM-as-judge rubric, CSV, plots) |

Diagram sources: `diagrams/` (e.g. `full_pipeline_landscape.mmd`, `02_summarization_pipeline.mmd`). Export PNGs after edits:

```bash
python scripts/export_architecture_diagrams.py
```

(Requires network access to the Kroki render service.)

---

## End-to-end pipeline

1. **Ingest** — Resolve dataset pointer (usually `latest`), `fetch_patient_rows`, or parse uploads via `CaseNoteUploadLoader`.
2. **Pre-synthesis** — `EvidenceRetriever.build_patient_evidence` applies taxonomies (e.g. DNI and Care Summary Guide terms). In parallel, `build_summary_data_profile` sets word targets and a coverage paragraph from the real timeline.
3. **Windowing** — `SummaryPromptWindowingBuilder` produces structured and raw note chunks within character budgets.
4. **Prompt** — Prompt template in `app/prompts/` assembles demographics, chunks, data coverage, and instructions.
5. **Generation** — `LlmService.generate_text`; if word count is outside the profile band, **one** rewrite with the same facts and citations.
6. **Post-process** — `build_grouped_narrative_evidence`, strip inline citations for the public narrative, timings, pipeline metrics, `living_status` from structured case-note fields.
7. **Response** — `GenerateSummaryResponse`; optional persistence to Turso `clients` when `PERSIST_CLIENT_SUMMARY_TO_CLIENTS` is true.

Separation of concerns: thin routers → `SummaryService` → core (retrieval, windowing, narrative assembly) → Turso / LLM / ingestion.

---

## Repository layout

```text
app/
  api/routers/          # summary, dataset, health
  core/                 # models, evidence_retriever, windowing, summary_data_profile, living_status_resolver, narrative_evidence
  db/                   # turso schema, taxonomy
  prompts/              # summarization prompt template
  services/             # SummaryService, TursoRepository, ingestion, LLM, windowing
  utils/                # config, decryptor, windowing defaults
diagrams/               # .mmd sources (and exported .png where checked in)
evaluation/             # batch runs, judge, CSV, plots
scripts/                # imports, architecture export, decrypt helpers
tests/
main.py
```

---

## Taxonomy and data (local)

Canonical table names: `app/db/taxonomy_constants.py`. Place CSV exports under a local **`data/`** directory (**gitignored**).

```bash
python scripts/import_taxonomy_csvs_to_turso.py
```

DNI-only (uses `DNI_CSV_PATH` or default under `data/`):

```bash
python scripts/import_dni_to_turso.py
```

Full imports replace each table from its CSV. Incremental upserts: `TaxonomyRepository` in code.

---

## API response shape (summary endpoint)

Successful responses follow `GenerateSummaryResponse`:

- **`demographics`** — Client identifier (LAS ID) and optional demographic fields.
- **`living_status`** — `deceased` | `alive` | `unknown` from structured **`deceased_flag`** on notes (`ClientLivingStatusResolver`), not free-text inference alone.
- **`timings`** — `total_seconds`, `llm_seconds`, `context_seconds` (seconds only).
- **`pipeline_metrics`** — e.g. `source_case_note_rows`, `llm_context_chunks_used`, `narrative_evidence_groups`.
- **`summary`** — `narrative` (reader-facing), `model_used`.
- **`evidence`** — Narrative sentence groups with row-level back-references.

Invalid or missing row references in the narrative can return **422** where enforced (`app/core/narrative_evidence.py`).

---

## Design notes

- **Routers** — `POST /summary` and related routes validate input and delegate to `SummaryService`.
- **Orchestration** — Load rows → salience + data profile → windowing → prompt → large language model (+ optional length retry) → grouped citations → timings / metrics / `living_status` → response.
- **Sentence-aligned output** — Grouped evidence ties sentences to cited rows; snippet selection is deterministic from the narrative and cited rows (no extra model call for snippets).
- **Structured flags** — Optional fields such as `deceased_flag`, `considered_disabled`, `lives_alone_flag` flow through ingestion, Turso, and retrieval.

---

## Running the service

1. **Dependencies** — Python 3.11+. Install application dependencies (FastAPI, Uvicorn, Pydantic, `python-dotenv`, `libsql`, and any Excel/decrypt libraries required for your ingestion path). Use the project lockfile or environment if provided.

2. **Environment** — Copy `.env.example` to `.env` and set Turso URL/token, `ADMIN_API_KEY`, gateway keys for the large language model, `DNI_CSV_PATH`, and optional windowing / import variables.

3. **Start**

```bash
uvicorn main:app --reload
```

**Turso** — If `TURSO_LOCAL_DB_PATH` is set, the app uses an **embedded replica**; if empty, **direct cloud** access. See `app/utils/turso_connection_info.py` startup logs.

---

## HTTP endpoints (short)

- **`GET /health`** — Public.
- **`POST /summary`** — Multipart: `las_id`, optional `file` for upload mode.
- **`POST /summary/batch`** — Batch parameters via headers (`X-Admin-Key` plus `X-All-Patients`, `X-Las-Ids`, `X-Max-Patients` as documented).
- **`GET /dataset/las-ids`**, **`GET /dataset/client-las-ids`** — Lists for the default dataset / clients table.
- Other **`/dataset/*`** routes for import and pointer management.

All except **`GET /health`** require **`X-Admin-Key`** matching `ADMIN_API_KEY`.

---

## Windowing and chunking

Production paths chunk structured retriever text and raw case-note lines using shared limits and overlap. A **tail chunk** may append so late timeline rows still appear.

Tune in `.env` (defaults in `app/utils/windowing_defaults.py`):

- `MAX_CHARS_PER_CHUNK`, `OVERLAP_CHARS`, `MAX_LLM_CHUNKS`
- `WINDOWING_HARD_MAX_EVENT_CHARS`, optional `WINDOWING_MAX_DETAIL_CHARS_PER_EVENT`

---

## Evaluation (reproducibility)

```bash
python -m evaluation 100,200,300
python -m evaluation -a
python -m evaluation -n myrun -o evaluation/outputs 50,51
```

- **Positional IDs** — LAS list; **`-a`** — all patients in dataset; **`-n`**, **`-o`**, **`--no-plot`** as needed.
- Successful runs can be scored with the **standard quality rubric** via the configured judge (`evaluation/standard_quality_rubric.py`, `evaluation/quality_scorer.py`).
- Outputs default under **`evaluation/outputs/`** (typically gitignored for local runs).

```bash
python -m evaluation.plot_results path/to/run.csv --output-dir evaluation/outputs
```

### Paper judge export and diagrams (repository root)

With a valid `.env` (gateway key and full config), regenerate rubric scores:

```bash
python scripts/run_paper_judge_export.py
```

Writes `evaluation_paper_export.csv` and `evaluation_paper_judge_raw.jsonl`.

Optional Seaborn plots from the export (line chart of rubric scores; illustrative RAG cost comparison vs open Haystack/LlamaIndex-style stacks):

```bash
python scripts/paper_diagrams_seaborn.py
```

Writes PNGs under `diagrams/paper/`.

---

## Case note import

```bash
python scripts/import_case_notes_to_turso.py
```

Set `CASE_NOTES_FILE_PATH` in `.env`. For large imports, if Hrana returns **stream not found** in embedded-replica mode, set **`CASE_NOTES_IMPORT_DIRECT_CLOUD=1`** for that script only.

---

## Optional persistence

When `PERSIST_CLIENT_SUMMARY_TO_CLIENTS` is true, successful `POST /summary` (and batch items) **upsert** narrative and demographics by `las_id` in Turso.

---

## Citation and research use

When referencing this artifact, use the paper title and venue once published. The codebase supports **reproduction** of the described pipeline; **evaluation metrics** and **cohort definitions** belong in the paper and in tracked evaluation outputs, not in this file.

---

## License

Internal / proprietary.
