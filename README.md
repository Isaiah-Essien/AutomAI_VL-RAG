# Redcar Patient Analysis Project

## Project Overview

This project implements an AI-powered analysis pipeline for patient casenotes, designed to generate longitudinal summaries and risk assessments over a 10-year period. The system processes redacted patient casenotes, creates semantic embeddings, and uses Large Language Models (LLMs) to generate professional narrative summaries and risk classifications.

![Summary 2](/screenshots/Summary_2.png)

## Project Architecture

### Data Flow Pipeline

1. **Data Preprocessing** → Clean and structure raw patient casenotes
2. **Time Windowing** → Organize notes into 6-month intervals for longitudinal analysis
3. **Embedding Generation** → Create semantic embeddings for each casenote
4. **LLM Summarization** → Generate narrative patient summaries using Vercel AI Gateway
5. **Risk Classification** → Analyze risk levels per time window and overall

## Key Technical Achievements

### 1. Data Preprocessing & Quality Assessment

- **Dataset Analysis**: Identified limitations in the original dataset (15 patients, 3,022 casenotes)
- **Quality Issues**: Noted inconsistent note lengths (mean: 87.5 words, median: 44 words), non-standardized casenote types (34 distinct types), and fragmented temporal coverage
- **AI Readiness Assessment**: Determined dataset insufficient for direct AI model training due to small sample size and data inconsistencies

### 2. Time Windowing Implementation

- **6-Month Interval Strategy**: Organized patient notes into consistent 6-month windows for longitudinal analysis
- **Patient-Specific Baseline**: Each patient's timeline starts from their first casenote date
- **Window Labeling**: Created systematic window identifiers (Window_00, Window_01, etc.) for temporal tracking

### 3. Semantic Embedding System
![Embedding Image](/screenshots/embedding_training.png)
- **Model Selection**: Implemented `all-MiniLM-L6-v2` from sentence-transformers for efficient embedding generation
- **Embedding Dimensions**: Created 384-dimensional vectors for each of 3,021 casenotes
- **Memory Optimization**: Processed embeddings in batches with progress tracking
- **Storage Efficiency**: Saved embeddings as float32 arrays with approximately 4.43 MB total memory usage

### 4. LLM-Powered Summarization
![Summary 1](/screenshots/Summary_1.png)
- **Vercel AI Gateway Integration**: Leveraged enterprise-grade LLM gateway for reliable model access
- **Model Flexibility**: Supported multiple model backends (GPT-4o-mini, GPT-4o, Claude-3.5-Sonnet)
- **Prompt Engineering**: Developed specialized prompts for UK social work context with person-centered, strengths-based language
- **Redaction Handling**: Implemented intelligent text cleaning to replace `[REDACTED_NAME]` with natural language equivalents

### 5. Risk Classification Framework

- **Multi-level Analysis**: Implemented window-level (6-month) and overall (10-year) risk assessment
- **Keyword-Based Heuristics**: Created rule-based risk indicators for High/Medium/Low classification
- **Evidence-Based Rationale**: Generated specific, contextual rationales for each risk classification

## Technical Implementation Details

### Data Processing Pipeline

```python
# Core workflow sequence
1. data_preprocess.py        # Initial cleaning and standardization
2. windowed_notes.py         # 6-month window creation  
3. embedding_generation.py   # Semantic embedding generation
4. patient_summaries.py   # LLM-powered narrative summaries
```

## Project Structure 
redcar_project/
├── src/                          # Source code
│   ├── data_preprocess.py        # Initial data cleaning
│   ├── windowed_notes.py         # 6-month window creation
│   ├── embedding_generation.py   # Sentence embedding generation
│   ├── vercel_llm_summaries.py   # LLM-powered summaries (primary)
│   ├── patient_summaries.py      # Basic summary generation
│   └── risk_classification.py    # Risk assessment logic *(Upcoming)*
├── data/                         # Processed data (gitignored)
│   ├── cleaned_patient_notes.csv
│   ├── patient_notes_windows.csv
│   ├── notes_with_embeddings.pkl
│   └── patient_summaries_vercel.json
├── .gitignore                   # Git exclusion rules
└── README.md                    # This documentation


## Key Algorithms & Techniques

### Temporal Windowing Algorithm:
- Calculates month differences from patient baseline
- Groups notes into sequential 6-month intervals
- Handles irregular note frequencies and gaps

### Embedding Generation:
- Uses Transformer-based sentence embeddings
- Implements batch processing for memory efficiency
- Normalizes embeddings for consistency

### LLM Integration Architecture:
- Environment variable based API key management
- Model fallback mechanisms for reliability
- Token limit management and cost optimization

### Risk Classification Logic: *(Planned)*
- Weighted keyword scoring system
- Temporal aggregation rules
- Evidence-based rationale generation

## Patient Summary Script: Detailed Operation

### Summary Generation Process

The `vercel_llm_summaries.py` script implements a sophisticated two-tier summarization system:

#### Data Preparation Phase:
- Loads patient embeddings and selects 12-15 most informative notes per patient
- Implements smart sampling: 40% recent notes, 40% middle timeline, 20% early notes
- Cleans redacted text, replacing `[REDACTED_NAME]` with natural terms like "the client"

#### Dual-Summary Generation:
- **Comprehensive Summary**: 150-200 word detailed narrative covering:
  - Current living situation and care arrangements
  - Key health conditions and care needs
  - Support received over time
  - Documented risks and concerns
  - Client strengths and preferences
  
- **Concise Summary**: 3-line encapsulation capturing:
  - Core patient situation
  - Primary care needs
  - Key risk factors or stability indicators

#### Model Selection Interface:
- Interactive model selection at runtime
- Available options via Vercel AI Gateway:
  - `openai/gpt-4o-mini` (recommended: fast, cost-effective)
  - `openai/gpt-4o` (enhanced quality)
  - `openai/gpt-3.5-turbo` (fastest, most economical)
  - `openai/gpt-4` (high precision)
  - `anthropic/claude-3-5-sonnet` (excellent narrative quality)

#### Validation & Accuracy:
- Generated summaries show near-perfect alignment with source data
- Each summary point can be traced back to specific casenotes
- Maintains factual accuracy while creating coherent narratives

## Security & Best Practices

### API Key Management
- **Environment Variables**: All API keys managed via `$env:AI_GATEWAY_API_KEY` pattern
- **No Hardcoded Secrets**: Zero API keys in source code or config files
- **Git Protection**: Comprehensive `.gitignore` to prevent accidental data/secret commits

### Data Privacy
- **Redaction Preservation**: Maintains original data privacy through automated text cleaning
- **No PII Storage**: Processed data contains no personally identifiable information
- **Controlled Outputs**: Generated summaries use generic references ("the client")

## Performance Characteristics

### Computational Requirements
- **Embedding Generation**: ~2-3 minutes for 3,021 notes on standard hardware
- **LLM Processing**: ~10-30 seconds per patient summary
- **Memory Usage**: ~4.5 MB for embeddings, minimal for text processing

### Cost Optimization
- **Model Selection**: Default to cost-effective `gpt-4o-mini` (~$0.00015/1K tokens)
- **Token Management**: Intelligent note selection and truncation
- **Batch Processing**: Sequential processing with rate limiting

## Limitations & Future Improvements

### Current Limitations
1. **Dataset Size**: Only 15 patients - below recommended threshold for robust AI training
2. **Note Consistency**: High variability in casenote depth and quality
3. **Temporal Gaps**: Incomplete 10-year coverage for all patients


# Redcar Patient Analysis Project  
## Risk Classification System (Deliverables 2–4)

## Overview
This document details the implementation of a comprehensive risk classification system for longitudinal patient casenote analysis. Building upon the summary generation foundation, this phase focuses on classifying patient risk levels across 6-month intervals and aggregating these assessments into an overall 10-year risk profile with evidence-based rationales.

The system addresses the critical need for structured risk assessment in social care planning, providing clinicians with actionable insights derived from often sparse and inconsistent patient documentation.

---

## Risk Classification Framework
The system implements three distinct clinical risk levels, each corresponding to specific care needs and intervention requirements.

### High Risk
Patients potentially needing long-term residential or nursing care. This classification signifies severe functional decline, significant safety concerns, complex medical needs requiring 24/7 supervision, or situations where home-based care is no longer viable or safe.

### Medium Risk
Patients potentially needing home support or structured care packages. This classification indicates that while the patient requires regular assistance with daily activities, they can remain in their home environment with appropriate support systems in place.

### Low Risk
Patients potentially needing minimal or low-level support. This classification reflects patients who are largely independent, stable in their condition, and require only occasional monitoring or check-ins rather than intensive intervention.

---

## Technical Implementation

### Adaptive Note Selection System
Given the highly variable nature of clinical documentation (ranging from 1 to 154 notes per 6-month window in our dataset), we developed a sophisticated adaptive selection algorithm. This system intelligently determines how many notes to analyze based on window size while ensuring temporal coverage and content diversity.

The selection logic employs a tiered approach:

- **1–3 notes**: All notes analyzed (100% coverage)  
- **4–20 notes**: 80–95% of notes selected  
- **21–100 notes**: 50–75% of notes selected  
- **101–1000 notes**: 25–40% of notes selected  
- **1000+ notes**: Power-law sampling up to 200 notes maximum  

This adaptive approach ensures that small windows receive comprehensive analysis while large windows are efficiently sampled without information loss, maintaining a balance between analytical depth and computational efficiency.

---

### Five-Phase Selection Process
The system employs a sophisticated five-phase selection process to ensure comprehensive temporal coverage and content diversity:

1. **Essential Temporal Anchors**  
   Always includes the first note (baseline), last note (current state), and middle note (progression)

2. **Stratified Temporal Distribution**  
   Distributes additional selected notes evenly across the timeline, preventing clustering

3. **Content-Based Enrichment**  
   Prioritizes longer, more detailed notes as they typically contain richer clinical information

4. **Semantic Diversity Optimization**  
   Where embeddings are available, selects notes that are semantically diverse to ensure coverage of different clinical concerns

5. **Completeness Assurance**  
   Fills any remaining selection slots with evenly spaced notes to reach the target sample size

---

## LLM Prompt Engineering
The core of the risk classification system uses carefully engineered prompts to guide the LLM to produce consistent, evidence-based assessments:

```python
system_prompt = """You are a clinical risk assessment specialist analyzing patient casenotes.
Your task is to classify risk level for each 6-month period.

RISK LEVEL DEFINITIONS:
- HIGH: Likely needs long-term residential/nursing care. Indicators: severe decline, safety concerns, complex needs requiring 24/7 supervision.
- MEDIUM: Likely needs home support/care package. Indicators: requires regular assistance but can remain at home with support.
- LOW: Likely needs minimal/low-level support. Indicators: mostly independent, stable with occasional monitoring.

Provide classification based SOLELY on evidence in the notes."""
```



## How to Run the Repository
### Prerequisites
- Python 3.8+ installed

- Vercel AI Gateway API key

- Required Python packages

## Installation & Setup

# Clone the repository
git clone <repository-url>
cd redcar_project

# Install required packages
- pip install pandas numpy sentence-transformers openai

- Set your Vercel AI Gateway API key (PowerShell)
`$env:AI_GATEWAY_API_KEY="your_vercel_gateway_key_here"`

- Alternative for bash/zsh
`export AI_GATEWAY_API_KEY="your_vercel_gateway_key_here"`

- Navigate to source directory
- cd src

### Step 1: Preprocess the data
python data_preprocess.py

### Step 2: Create 6-month time windows
python windowed_notes.py

### Step 3: Generate semantic embeddings
python embedding_generation.py

### Step 4: Generate patient summaries (with model selection)
python patient_summaries.py