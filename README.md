# Redcar Long-Term Summary Service

A FastAPI service that generates structured, citation-backed long-term
summaries from case note datasets (.xlsx encrypted or .csv redacted).

------------------------------------------------------------------------
## Overview

This project implements AI-driven inference mechanisms for analyzing patient care notes using advanced NLP techniques. It processes redacted healthcare/social care patient data from the Redcar dataset to generate clinical summaries over extended care periods.


This service:

-   Ingests structured case note data
-   Deterministically retrieves key evidence (DNI events, safeguarding,
    recent context)
-   Generates a 150--220 word longitudinal narrative using an LLM
-   Enforces inline row-level citations (e.g., `[r123]`)
-   Converts the narrative into sentence-aligned evidence
-   Returns structured, UI-ready output

The system is built with clear separation of concerns: - API layer (thin
controllers) - Service layer (application orchestration) - Core logic
(evidence + narrative processing) - Infrastructure services (LLM,
ingestion, DNI catalog)

------------------------------------------------------------------------

## Updated Architecture

app/ ├── api/ │ ├── routers/ │ │ └── summary.py \# Thin FastAPI endpoint
│ └── deps.py \# Dependency wiring │ ├── core/ │ ├── models.py \# All
Pydantic domain + response models │ ├── narrative_evidence.py \#
Sentence-aligned evidence builder │ └── stopwords.py \# Deterministic
keyword filtering │ ├── services/ │ ├── summary_service.py \#
Orchestration layer (main use-case) │ ├── ingestion_service.py │ ├──
llm_service.py │ └── dni_catalog.py │ ├── prompts/ │ └──
redcar_prompt_v1.py │ └── utils/ └── config.py

------------------------------------------------------------------------

## Key Design Decisions

### 1. Thin Endpoint

The `/summary` endpoint only: - Accepts file + `las_id` - Delegates
everything to `SummaryService`

All heavy logic lives outside the router.

------------------------------------------------------------------------

### 2. SummaryService (Application Layer)

`SummaryService` orchestrates:

1.  File ingestion
2.  Patient grouping
3.  Deterministic evidence retrieval
4.  Prompt construction
5.  LLM generation (+ one retry if length out of bounds)
6.  Citation validation
7.  Sentence-aligned evidence extraction
8.  Structured API response creation

------------------------------------------------------------------------

### 3. Sentence-Aligned Evidence

Evidence is now:

-   One entry per narrative sentence (if citations exist)
-   Each entry contains:
    -   A short highlight snippet (2--4 words)
    -   Nested row references
-   Snippets are extracted from within the sentence itself
-   Not full sentences
-   Not generic DNI labels

This enables precise frontend highlighting instead of coloring entire
sentences.

------------------------------------------------------------------------

### 4. Deterministic Highlight Selection

Highlight snippets are chosen by:

-   Anchoring to cited rows (`casenote_type` + `casenote_details`)
-   Preferring overlap between sentence tokens and source row tokens
-   Falling back to informative sentence n-grams
-   Avoiding stopwords and filler verbs

No additional LLM calls are used for snippet extraction.

------------------------------------------------------------------------

### 5. LLM Timing

The response includes a single timing field:

llm_response_time_s: float

Measured in seconds (rounded to 3 decimal places).

------------------------------------------------------------------------

## API Response Shape

{ "demographics": { ... }, "llm_response_time_s": 10.224, "summary": {
"narrative": "...", "model_used": "meta/llama-4-maverick" }, "evidence":
\[ { "snippet": "capability questionnaire", "rows": \[ { "row_id": 393,
"casenote_date": "2024-03-25T13:46:00", "casenote_type": "Telephone Call
(Out)", "dni_type": "Disability" } \] } \] }

------------------------------------------------------------------------

## Running the Service

### 1. Install dependencies

pip install -r requirements.txt

### 2. Set environment variables

Ensure configuration for: - DNI CSV path - LLM API keys - Decryption
settings (if using encrypted Excel)

### 3. Start FastAPI

uvicorn app.main:app --reload

------------------------------------------------------------------------

## Endpoint

### POST `/summary`

Multipart Form Data:

-   `las_id` (int)
-   `file` (.xlsx or .csv)

Returns structured narrative + sentence-aligned evidence.

------------------------------------------------------------------------

## Production Principles Applied

-   Deterministic evidence retrieval
-   Strict citation validation (422 if invalid row_ids)
-   Clear separation of concerns
-   Testable service layer
-   No print statements
-   Structured, frontend-ready response model
-   Zero hallucinated facts (row-backed only)

------------------------------------------------------------------------

## License

Internal / Proprietary
