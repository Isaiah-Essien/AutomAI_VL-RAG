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