# Redcar Long-Term Summary Service

FastAPI service that generates structured, citation-backed longitudinal summaries from case-note history stored in Turso or supplied via upload (encrypted `.xlsx` or redacted `.csv`).

## What it does

- Loads all case-note rows for a client (LAS ID) from the active dataset or from an uploaded file.
- Runs a **salience pass** (rules + DNI / Care Summary Guide catalogues) over **existing notes only**—no new clinical facts are invented before the language model runs.
- Builds a **data profile** (note volume, timeline span, gaps) so the prompt includes honest **data coverage** language and a **dynamic min–max word band** for the narrative.
- Chunks structured retriever output and raw note text for the LLM when **windowing** is enabled (see below).
- Calls the LLM once (plus **one optional rewrite** if the draft is outside the word band).
- Aligns sentences to source rows for audit-style **grouped citations** after the draft exists.
- Returns demographics, **`living_status`** (from structured `deceased_flag` on notes), **timings**, **pipeline metrics**, narrative, and grouped citations.

Separation of concerns: thin routers → `SummaryService` orchestration → core (retrieval, windowing, narrative assembly) → Turso / LLM / ingestion.

## Summarization flow (end-to-end)

1. **Ingest path** — Resolve dataset pointer (usually `latest`), `fetch_patient_rows`, or parse upload via `CaseNoteUploadLoader`.
2. **Pre-synthesis** — `EvidenceRetriever.build_patient_evidence` highlights priority lines using DNI and guide-term taxonomies loaded at startup. In parallel, `build_summary_data_profile` sets word targets and a coverage paragraph from the real timeline.
3. **Windowing** — `SummaryPromptWindowingBuilder` produces structured and raw note chunks within configured character budgets.
4. **Prompt** — `RedcarPromptV1.build` assembles demographics, chunks, data coverage, and instructions.
5. **Generation** — `LlmService.generate_text`; if word count is outside the profile band, **one** rewrite with the same facts and citations.
6. **Post-process** — `build_grouped_narrative_evidence`, strip inline citations for the public narrative, build timings and pipeline metrics, resolve `living_status` from case-note rows.
7. **Response** — `GenerateSummaryResponse`; optional upsert to Turso `clients` when `PERSIST_CLIENT_SUMMARY_TO_CLIENTS` is true.

Mermaid sources live under `diagrams/` (e.g. `full_pipeline_landscape.mmd`, `02_summarization_pipeline.mmd`, `05_stakeholder_summary_flow.mmd`). Regenerate the landscape PNG after editing:

```bash
python scripts/export_architecture_diagrams.py
```

(Requires network access to the Kroki render service.)

## What changed recently (high level)

- **API contract** — `timings` exposes only **seconds**: `total_seconds`, `llm_seconds`, `context_seconds`. Row counts, chunk counts, and narrative evidence group counts are under **`pipeline_metrics`**, not mixed into timings.
- **`living_status`** — `deceased` | `alive` | `unknown`, derived from structured **`deceased_flag`** on loaded rows (`ClientLivingStatusResolver`), not from free-text inference alone.
- **Case-note model** — Optional structured flags (`deceased_flag`, `considered_disabled`, `lives_alone_flag`) flow through ingestion, Turso, and retrieval.
- **Taxonomy** — Care Summary Guide CSVs (interventions, outcomes, patterns, risks, trends) plus DNI; import scripts under `scripts/`.
- **Bulk import** — `scripts/import_case_notes_to_turso.py` supports resume and optional `CASE_NOTES_IMPORT_DIRECT_CLOUD=1` for long runs against Turso cloud.
- **Clarity** — Diagrams and docs describe **salience / anchor-to-record** before the LLM and **sentence-to-row audit** after the draft, so “evidence before summary” is framed as **selection from the record**, not fabrication.

## Repository layout (sketch)

```text
app/
  api/routers/          # summary, dataset, health
  core/                 # models, evidence_retriever, windowing, summary_data_profile, living_status_resolver, narrative_evidence
  db/                   # turso schema, taxonomy
  prompts/              # redcar_prompt_v1
  services/             # SummaryService, TursoRepository, ingestion, LLM, windowing
  utils/                # config, decryptor, windowing defaults
diagrams/               # .mmd sources (and exported .png where checked in)
evaluation/             # batch runs, judge, CSV, plots
scripts/                # imports, architecture export, decrypt helpers
tests/
main.py
```

## Taxonomy in Turso (DNI + guide terms)

Canonical table names are in `app/db/taxonomy_constants.py`. Place CSV exports under a local **`data/`** directory (that folder is **gitignored**; keep copies on your machine or object storage).

Import all guide-term tables and DNI-related taxonomy:

```bash
python scripts/import_taxonomy_csvs_to_turso.py
```

DNI-only (uses `DNI_CSV_PATH` or default under `data/`):

```bash
python scripts/import_dni_to_turso.py
```

Full imports replace each table from its CSV. For incremental upserts, use `TaxonomyRepository` helpers as documented in code.

## API response shape (summary)

Successful summary responses are `GenerateSummaryResponse`-shaped:

- **`demographics`** — LAS ID and optional demographic fields.
- **`living_status`** — `deceased` | `alive` | `unknown` (structured flags on notes).
- **`timings`** — `total_seconds`, `llm_seconds`, `context_seconds` (wall-clock seconds only).
- **`pipeline_metrics`** — e.g. `source_case_note_rows`, `llm_context_chunks_used`, `narrative_evidence_groups`.
- **`summary`** — `narrative` (reader-facing), `model_used`; internal `narrative_cited` may be excluded from OpenAPI for public routes.
- **`evidence`** — List of narrative sentence groups with row-level back-references.

Older top-level fields such as `llm_response_time_s` / `llm_api_time_s` are **removed**; use `timings` instead.

## Key design notes

### Thin routers

`POST /summary` and related routes validate input and delegate to `SummaryService`.

### SummaryService

Orchestrates: load rows → salience + data profile → windowing → prompt → LLM (+ optional length retry) → grouped citations → timings / metrics / `living_status` → response.

### Sentence-aligned output

Grouped evidence entries tie narrative sentences to cited rows (snippet highlights, nested row metadata). Snippet selection is deterministic from the narrative and cited rows (no extra LLM for snippets).

### Citations

Invalid or missing row references in the narrative can surface as **422** validation errors where enforced (`app/core/narrative_evidence.py`).

## Running the service

1. **Dependencies** — Python 3.11+. Install packages used by the app (e.g. FastAPI, Uvicorn, Pydantic, `python-dotenv`, `libsql`, and any Excel/decrypt libraries your ingestion path needs). Use your team’s lockfile or environment if you have one.

2. **Environment** — Copy `.env.example` to `.env` and set Turso URL/token, `ADMIN_API_KEY`, `AI_GATEWAY_KEY` (or equivalent), `DNI_CSV_PATH`, and optional windowing / import variables.

3. **Start**

```bash
uvicorn main:app --reload
```

**Turso mode** — If `TURSO_LOCAL_DB_PATH` is set, the app uses an **embedded replica**; if empty, it uses **direct cloud** access. See startup logs from `app/utils/turso_connection_info.py`.

## Endpoints (short)

- **`GET /health`** — Public.
- **`POST /summary`** — Multipart: `las_id`, optional `file` for upload mode.
- **`POST /summary/batch`** — Batch parameters via headers (`X-Admin-Key` plus `X-All-Patients`, `X-Las-Ids`, `X-Max-Patients` as documented).
- **`GET /dataset/las-ids`**, **`GET /dataset/client-las-ids`** — LAS lists for the default dataset / clients table.
- Other **`/dataset/*`** routes for import and pointer management.

All except **`GET /health`** require header **`X-Admin-Key`** matching `ADMIN_API_KEY`.

## Windowing and chunking

Windowing is on for production API paths: structured retriever text and raw case-note JSON lines are chunked using shared character limits and overlap. If forward chunking stops before the end of the timeline, a **tail chunk** may append so late rows still appear.

Tune in `.env` (defaults in `app/utils/windowing_defaults.py`; wiring via `get_settings`):

- `MAX_CHARS_PER_CHUNK`, `OVERLAP_CHARS`, `MAX_LLM_CHUNKS`
- `WINDOWING_HARD_MAX_EVENT_CHARS`, optional `WINDOWING_MAX_DETAIL_CHARS_PER_EVENT`

## Evaluation (research)

```bash
python -m evaluation 100,200,300
python -m evaluation -a
python -m evaluation -n myrun -o evaluation/outputs 50,51
```

- **`IDS`** — positional LAS list; **`-a`** — all patients in dataset; **`-n`**, **`-o`**, **`--no-plot`** as needed.
- Each run is scored with the standard LLM judge rubric when configured.
- Outputs default under **`evaluation/outputs/`** (ignored by git for local runs).

```bash
python -m evaluation.plot_results path/to/run.csv --output-dir evaluation/outputs
```

## Case note import

```bash
python scripts/import_case_notes_to_turso.py
```

Set `CASE_NOTES_FILE_PATH` in `.env`. For large imports, if Hrana returns **stream not found** in embedded-replica mode, set **`CASE_NOTES_IMPORT_DIRECT_CLOUD=1`** for that script only.

## Turso `clients` table

When `PERSIST_CLIENT_SUMMARY_TO_CLIENTS` is true, successful `POST /summary` (and batch items) **upsert** narrative and demographics by `las_id`.

## SQL helpers

Example listing queries can live in a local **`sql/`** directory (also **gitignored**). Equivalent logic is available via `GET /dataset/las-ids` and `GET /dataset/client-las-ids`.

## License

Internal / proprietary.
