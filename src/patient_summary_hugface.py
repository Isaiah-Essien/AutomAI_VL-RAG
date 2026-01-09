import pandas as pd
import numpy as np
import json
import os
from datetime import datetime
import time
import warnings
import requests
import re
import math
from typing import List, Dict

warnings.filterwarnings('ignore')

# Professional metrics libraries
try:
    from rouge_score import rouge_scorer
    ROUGE_AVAILABLE = True
except ImportError:
    print("Warning: rouge-score not installed. Install with: pip install rouge-score")
    ROUGE_AVAILABLE = False

try:
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
    from nltk.tokenize import word_tokenize
    import nltk

    # Download NLTK data if not present
    try:
        nltk.data.find('tokenizers/punkt')
        nltk.data.find('tokenizers/punkt_tab')
    except LookupError:
        print("Downloading NLTK punkt data...")
        nltk.download('punkt', quiet=True)
        nltk.download('punkt_tab', quiet=True)

    BLEU_AVAILABLE = True
except ImportError:
    print("Warning: nltk not installed. Install with: pip install nltk")
    BLEU_AVAILABLE = False

try:
    from bert_score import score as bert_score
    BERT_SCORE_AVAILABLE = True
except ImportError:
    print("Warning: bert-score not installed. Install with: pip install bert-score")
    BERT_SCORE_AVAILABLE = False
except Exception as e:
    print(f"Warning: BERTScore initialization failed: {e}")
    BERT_SCORE_AVAILABLE = False

print("=" * 70)
print("COMPARATIVE MODEL ANALYSIS FOR MEDICAL SUMMARIES - HUGGING FACE")
print("=" * 70)


def setup_huggingface_client():
    """Set up Hugging Face inference endpoint client"""
    api_key = os.getenv('HUGGINGFACE_API_KEY')

    if not api_key:
        try:
            with open('../config/huggingface_key.txt', 'r') as f:
                api_key = f.read().strip()
        except:
            print(" Hugging Face API key not found.")
            print("Please either:")
            print("1. Set environment variable: HUGGINGFACE_API_KEY=your_key")
            print("2. Create file: ../config/huggingface_key.txt with your key")
            print("3. Enter your key now:")
            api_key = input("Hugging Face API key: ").strip()

    print(f" API key (first 8 chars): {api_key[:8]}...")

    # Test connection
    try:
        headers = {"Authorization": f"Bearer {api_key}"}
        test_payload = {"inputs": "Say 'Connection test successful'"}

        response = requests.post(
            'https://bqxk5bq2tp7w1awi.us-east-1.aws.endpoints.huggingface.cloud',
            headers=headers,
            json=test_payload,
            timeout=10
        )

        if response.status_code == 200:
            print(" Connected to Hugging Face Inference Endpoint")
            return {
                'api_key': api_key,
                'headers': headers
            }
        else:
            print(f" Connection failed: HTTP {response.status_code}")
            return None
    except Exception as e:
        print(f" Connection failed: {e}")
        return None


def load_patient_data_smart(df, patient_id, max_notes=15):
    """Smart loading of patient data"""
    patient_df = df[df['LAS_ID'] == patient_id].copy()

    if len(patient_df) == 0:
        return None

    patient_df = patient_df.sort_values('CASENOTE_DATE')
    total = len(patient_df)

    if total > max_notes:
        indices = []
        recent_count = int(max_notes * 0.4)
        indices.extend(patient_df.tail(recent_count).index.tolist())

        middle_count = int(max_notes * 0.4)
        middle_start = total // 2 - middle_count // 2
        middle_indices = patient_df.iloc[middle_start:middle_start +
                                         middle_count].index.tolist()
        indices.extend(middle_indices)

        early_count = max_notes - recent_count - middle_count
        if early_count > 0:
            indices.extend(patient_df.head(early_count).index.tolist())

        indices = list(set(indices))
        patient_df = patient_df.loc[indices].sort_values('CASENOTE_DATE')

    notes_for_llm = []
    for _, row in patient_df.iterrows():
        note_date = row['CASENOTE_DATE'].strftime('%Y-%m-%d')
        note_type = row.get('CASENOTE_TYPE', 'Note')
        note_content = str(row['CASENOTE_DETAILS'])

        note_content = note_content.replace('[REDACTED_NAME]', 'the client')
        note_content = note_content.replace('[REDACTED_SURNAME]', 'the client')
        note_content = note_content.replace('[REDACTED_NUMBERS]', '')
        note_content = note_content.replace('[REDACTED]', '')
        note_content = note_content.replace('[REDACTED_ADDRESS]', 'their home')

        if len(note_content) > 500:
            note_content = note_content[:497] + "..."
        notes_for_llm.append(f"{note_date} ({note_type}): {note_content}")

    start_date = patient_df['CASENOTE_DATE'].min().strftime('%Y-%m-%d')
    end_date = patient_df['CASENOTE_DATE'].max().strftime('%Y-%m-%d')

    return {
        'patient_id': patient_id,
        'date_range': f"{start_date} to {end_date}",
        'total_notes': len(df[df['LAS_ID'] == patient_id]),
        'notes_analysed': len(patient_df),
        'all_notes': '\n'.join(notes_for_llm)
    }


def generate_summary_with_model(client_info, patient_context, model):
    '''
    Generate summary using specific model with timing measurement.
    '''
    system_prompt = """You are an experienced UK social worker creating client summaries. Use person-centered, strengths-based language (e.g., "living with dementia" instead of "suffering from dementia"), avoiding stigma, and highlight the client's humanity, preferences, and any cultural or identity factors. Base everything ONLY on provided notes - do not assume or invent details."""

    user_prompt = f"""Create a concise, narrative-style summary (150-220 words) of a client's journey, designed for UK social workers to quickly understand the client's situation from provided case notes and assessments. Base the summary solely on available data only do not assume or invent details. The summary should read like a compelling story, focusing on the "golden thread" of the client's life and care needs, avoiding analytical or overly detailed breakdowns. Include the following key elements, if available: age, current placement (e.g., home, care home), care arrangements (e.g., carer visits, 24-hour care), past medical and psychiatric history, family involvement, chronic issues, current risks (e.g., falls, self-neglect), clinical description, specific support needs (e.g., dressing, meals), and relevant legal or medical statuses (e.g., DOLS, DNACPR, allergies). Prioritize a human-centered, empathetic tone that highlights the client's circumstances and care context. Use person-centered, strengths-based language (e.g., "living with dementia" instead of "suffering from dementia"), avoiding stigma, and highlight the client's humanity, preferences, and any cultural or identity factors.
Follow this outline: a. Introduction: Start with basic demographics (e.g., age, gender if relevant) and current living situation. b. Journey: Summarise key life events, past medical/psychiatric history, family involvement, and chronic issues.  c. Current Context: Describe placement (e.g., home, care home), care arrangements (e.g., carer visits, 24-hour support), risks (e.g., falls, self-neglect), clinical needs, specific support requirements (e.g., assistance with dressing, meals), and legal/medical statuses (e.g., DoLS, DNACPR, allergies, safeguarding concerns). d. Outlook: End with strengths, preferences, and potential next steps if evident.

SAMPLE OUTPUT
For example: "Ahmed, a resilient 78-year-old widower from a South Asian background, lives independently at home with daily support from his daughter and community carers. His journey includes managing diabetes and a history of depression following migration, but he draws strength from his faith and gardening hobby. Currently, he faces mobility risks from arthritis, requiring twice-daily visits for medication and meal prep, under a DoLS authorisation. He prefers culturally appropriate meals and values family involvement in decisions."

CLIENT INFO:
- Patient ID: {patient_context['patient_id']}
- Time period: {patient_context['date_range']}
- Total notes in record: {patient_context['total_notes']}

CASE NOTES:
{patient_context['all_notes']}

Now create a similar narrative summary for this client using ONLY the information provided above. Use "the client" when referring to the person (names are redacted)."""

    try:
        start_time = time.perf_counter()

        # For Hugging Face: combine system and user prompts
        full_prompt = f"{system_prompt}\n\n{user_prompt}"

        payload = {"inputs": full_prompt}

        response = requests.post(
            'https://bqxk5bq2tp7w1awi.us-east-1.aws.endpoints.huggingface.cloud',
            headers=client_info['headers'],
            json=payload,
            timeout=60
        )

        end_time = time.perf_counter()
        response_time_ms = int((end_time - start_time) * 1000)

        if response.status_code == 200:
            result = response.json()
            # Extract generated text
            if isinstance(result, list) and len(result) > 0:
                if 'generated_text' in result[0]:
                    summary = result[0]['generated_text'].strip()
                else:
                    summary = str(result[0]).strip()
            else:
                summary = str(result).strip()
            return summary, None, response_time_ms
        else:
            return None, f"HTTP {response.status_code}: {response.text[:200]}", 0
    except Exception as e:
        return None, str(e), 0


def generate_rationale_with_model(client_info, summary, model):
    '''
    Generate care rationale with specific model with timing measurement.
    '''
    prompt = f"""Based on this client summary, provide a concise professional assessment (MAXIMUM 3 LINES) that captures the essence of the client's situation. Focus on:

1. Key risks or safeguarding concerns
2. Primary care needs and support requirements
3. Strengths or positive factors
4. Critical next steps or considerations
5. Highlight if the client is alive or deceased, if need be: Only mention this rule 5 if it is relevant to the summary provided and the client is deceased

Summary: {summary}

Professional Assessment (be specific, evidence-based, and concise):"""

    try:
        start_time = time.perf_counter()

        payload = {"inputs": prompt}

        response = requests.post(
            'https://bqxk5bq2tp7w1awi.us-east-1.aws.endpoints.huggingface.cloud',
            headers=client_info['headers'],
            json=payload,
            timeout=30
        )

        end_time = time.perf_counter()
        response_time_ms = int((end_time - start_time) * 1000)

        if response.status_code == 200:
            result = response.json()
            # Extract generated text
            if isinstance(result, list) and len(result) > 0:
                if 'generated_text' in result[0]:
                    rationale = result[0]['generated_text'].strip()
                else:
                    rationale = str(result[0]).strip()
            else:
                rationale = str(result).strip()
            return rationale, None, response_time_ms
        else:
            return "Requires ongoing support based on documented needs.", f"HTTP {response.status_code}", 0
    except Exception as e:
        return "Requires ongoing support based on documented needs.", str(e), 0


def compute_rouge_score_professional(reference_text: str, generated_text: str) -> Dict[str, float]:
    '''
    Compute ROUGE scores using the official Google Research rouge-score library.
    '''
    if not ROUGE_AVAILABLE:
        return {'rouge1': 0.0, 'rouge2': 0.0, 'rougeL': 0.0}

    try:
        scorer = rouge_scorer.RougeScorer(
            ['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
        scores = scorer.score(reference_text, generated_text)

        return {
            'rouge1': round(scores['rouge1'].fmeasure, 4),
            'rouge2': round(scores['rouge2'].fmeasure, 4),
            'rougeL': round(scores['rougeL'].fmeasure, 4)
        }
    except Exception as e:
        print(f"Warning: ROUGE calculation failed: {e}")
        return {'rouge1': 0.0, 'rouge2': 0.0, 'rougeL': 0.0}


def compute_bleu_score_professional(reference_text: str, generated_text: str) -> float:
    '''
    Compute BLEU score using NLTK library.
    '''
    if not BLEU_AVAILABLE:
        return 0.0

    try:
        ref_tokens = word_tokenize(reference_text.lower())
        gen_tokens = word_tokenize(generated_text.lower())

        references = [ref_tokens]
        smoothing = SmoothingFunction().method1

        bleu_score = sentence_bleu(
            references,
            gen_tokens,
            weights=(0.25, 0.25, 0.25, 0.25),
            smoothing_function=smoothing
        )

        return round(bleu_score, 4)
    except Exception as e:
        print(f"Warning: BLEU calculation failed: {e}")
        return 0.0


def compute_bert_score_professional(reference_text: str, generated_text: str) -> Dict[str, float]:
    '''
    Compute BERTScore using the official bert-score library.
    '''
    if not BERT_SCORE_AVAILABLE:
        return {'bert_precision': 0.0, 'bert_recall': 0.0, 'bert_f1': 0.0}

    try:
        P, R, F1 = bert_score(
            [generated_text],
            [reference_text],
            lang='en',
            model_type='roberta-large',
            verbose=False
        )

        return {
            'bert_precision': round(P.item(), 4),
            'bert_recall': round(R.item(), 4),
            'bert_f1': round(F1.item(), 4)
        }
    except Exception as e:
        print(f"Warning: BERTScore calculation failed: {e}")
        return {'bert_precision': 0.0, 'bert_recall': 0.0, 'bert_f1': 0.0}


def compute_medical_keyword_coverage(reference_text: str, generated_text: str) -> float:
    '''
    Compute Medical/Social Work Keyword Coverage Score.
    '''
    MEDICAL_KEYWORDS = {
        'dementia', 'alzheimer', 'diabetes', 'hypertension', 'arthritis',
        'depression', 'anxiety', 'stroke', 'heart failure', 'copd',
        'parkinson', 'cancer', 'osteoporosis', 'falls', 'mobility',
        'safeguarding', 'dols', 'dnacpr', 'capacity', 'vulnerable',
        'carer', 'care home', 'residential', 'domiciliary', 'supported',
        'independent', 'assistance', 'support plan', 'risk assessment',
        'medication', 'prescription', 'allergy', 'treatment', 'therapy',
        'rehabilitation', 'physiotherapy', 'occupational', 'clinical',
        'mental health act', 'care act', 'social services', 'local authority',
        'commissioning', 'assessment', 'review', 'multidisciplinary',
        'personal care', 'meal preparation', 'dressing', 'bathing',
        'continence', 'nutrition', 'hydration', 'wound care', 'pressure care'
    }

    def extract_keywords(text: str) -> set:
        text_lower = text.lower()
        found_keywords = set()

        for keyword in MEDICAL_KEYWORDS:
            if ' ' in keyword:
                if keyword in text_lower:
                    found_keywords.add(keyword)
            else:
                if re.search(r'\b' + re.escape(keyword) + r'\b', text_lower):
                    found_keywords.add(keyword)

        return found_keywords

    ref_keywords = extract_keywords(reference_text)
    gen_keywords = extract_keywords(generated_text)

    if not ref_keywords:
        return 0.0

    matched_keywords = ref_keywords.intersection(gen_keywords)
    coverage = len(matched_keywords) / len(ref_keywords)

    return round(coverage, 4)


def evaluate_summary_quality(generated_summary: str, reference_notes: str) -> dict:
    '''
    Evaluate summary quality using professional metrics.
    '''
    rouge_scores = compute_rouge_score_professional(
        reference_notes, generated_summary)
    bleu_score = compute_bleu_score_professional(
        reference_notes, generated_summary)
    bert_scores = compute_bert_score_professional(
        reference_notes, generated_summary)
    keyword_coverage = compute_medical_keyword_coverage(
        reference_notes, generated_summary)

    composite_score = (
        0.30 * rouge_scores['rougeL'] +
        0.30 * bert_scores['bert_f1'] +
        0.20 * bleu_score +
        0.20 * keyword_coverage
    )

    return {
        'ROUGE1_Score': rouge_scores['rouge1'],
        'ROUGE2_Score': rouge_scores['rouge2'],
        'ROUGEL_Score': rouge_scores['rougeL'],
        'BLEU_Score': bleu_score,
        'BERT_Precision': bert_scores['bert_precision'],
        'BERT_Recall': bert_scores['bert_recall'],
        'BERT_F1_Score': bert_scores['bert_f1'],
        'Medical_Keyword_Coverage': keyword_coverage,
        'Composite_Score': round(composite_score, 4),
        'Word_Count': len(generated_summary.split())
    }


def get_top_medical_models():
    """Return Hugging Face models to test"""
    return [
        'huggingface/PMC_LLaMA_13B'
    ]


def process_patient_with_selected_models(client_info, patient_id, patient_context):
    """Process single patient with selected best models including timing measurements"""
    models = get_top_medical_models()
    patient_results = []

    print(f"\n  Processing with {len(models)} selected models...")

    for model in models:
        print(f"     → {model}")

        # Generate summary with timing
        summary, summary_error, summary_time_ms = generate_summary_with_model(
            client_info, patient_context, model)

        if summary:
            # Generate rationale with timing
            rationale, rationale_error, rationale_time_ms = generate_rationale_with_model(
                client_info, summary, model)

            # Evaluate the output quality using professional metrics
            evaluation = evaluate_summary_quality(
                summary, patient_context['all_notes'])

            # Calculate total processing time
            total_time_ms = summary_time_ms + rationale_time_ms

            # Calculate tokens per second (estimated)
            summary_word_count = len(summary.split())
            summary_token_est = int(summary_word_count * 1.3)
            rationale_word_count = len(rationale.split()) if rationale else 0
            rationale_token_est = int(rationale_word_count * 1.3)
            total_tokens_est = summary_token_est + rationale_token_est

            summary_tokens_per_sec = int(
                (summary_token_est / summary_time_ms) * 1000) if summary_time_ms > 0 else 0
            rationale_tokens_per_sec = int(
                (rationale_token_est / rationale_time_ms) * 1000) if rationale_time_ms > 0 else 0
            avg_tokens_per_sec = int(
                (total_tokens_est / total_time_ms) * 1000) if total_time_ms > 0 else 0

            result = {
                'LAS_ID': patient_id,
                'Model': model,
                'Provider': model.split('/')[0],
                'Model_Name': model.split('/')[1] if '/' in model else model,
                'Client_Summary': summary,
                'Assessment_Summary': rationale,
                'Summary_Generation_Time_ms': summary_time_ms,
                'Assessment_Generation_Time_ms': rationale_time_ms,
                'Total_Processing_Time_ms': total_time_ms,
                'Summary_Tokens_per_Second': summary_tokens_per_sec,
                'Assessment_Tokens_per_Second': rationale_tokens_per_sec,
                'Average_Tokens_per_Second': avg_tokens_per_sec,
                'Date_Range': patient_context['date_range'],
                'Total_Notes': patient_context['total_notes'],
                'Notes_Analysed': patient_context['notes_analysed'],
                'ROUGE1_Score': evaluation['ROUGE1_Score'],
                'ROUGE2_Score': evaluation['ROUGE2_Score'],
                'ROUGEL_Score': evaluation['ROUGEL_Score'],
                'BLEU_Score': evaluation['BLEU_Score'],
                'BERT_Precision': evaluation['BERT_Precision'],
                'BERT_Recall': evaluation['BERT_Recall'],
                'BERT_F1_Score': evaluation['BERT_F1_Score'],
                'Medical_Keyword_Coverage': evaluation['Medical_Keyword_Coverage'],
                'Composite_Score': evaluation['Composite_Score'],
                'Word_Count': evaluation['Word_Count'],
                'Summary_Error': summary_error if summary_error else '',
                'Rationale_Error': rationale_error if rationale_error else '',
                'Generated_At': datetime.now().isoformat(),
                'Success': True
            }
            patient_results.append(result)
        else:
            result = {
                'LAS_ID': patient_id,
                'Model': model,
                'Provider': model.split('/')[0],
                'Model_Name': model.split('/')[1] if '/' in model else model,
                'Client_Summary': '',
                'Assessment_Summary': '',
                'Summary_Generation_Time_ms': 0,
                'Assessment_Generation_Time_ms': 0,
                'Total_Processing_Time_ms': 0,
                'Summary_Tokens_per_Second': 0,
                'Assessment_Tokens_per_Second': 0,
                'Average_Tokens_per_Second': 0,
                'Date_Range': patient_context['date_range'],
                'Total_Notes': patient_context['total_notes'],
                'Notes_Analysed': patient_context['notes_analysed'],
                'ROUGE1_Score': 0.0,
                'ROUGE2_Score': 0.0,
                'ROUGEL_Score': 0.0,
                'BLEU_Score': 0.0,
                'BERT_Precision': 0.0,
                'BERT_Recall': 0.0,
                'BERT_F1_Score': 0.0,
                'Medical_Keyword_Coverage': 0.0,
                'Composite_Score': 0.0,
                'Word_Count': 0,
                'Summary_Error': summary_error if summary_error else 'Unknown error',
                'Rationale_Error': '',
                'Generated_At': datetime.now().isoformat(),
                'Success': False
            }
            patient_results.append(result)

        time.sleep(0.3)

    return patient_results


def convert_to_hierarchical_json(df):
    """
    Convert flat DataFrame to hierarchical JSON structure
    """
    hierarchical_data = []

    for las_id, group in df.groupby('LAS_ID'):
        patient_entry = {
            'LAS_ID': int(las_id),
            'models': []
        }

        for _, row in group.iterrows():
            model_entry = {
                'Model': row['Model'],
                'Provider': row['Provider'],
                'Model_Name': row['Model_Name'],
                'Client_Summary': row['Client_Summary'],
                'Assessment_Summary': row['Assessment_Summary'],
                'Summary_Generation_Time_ms': int(row['Summary_Generation_Time_ms']),
                'Assessment_Generation_Time_ms': int(row['Assessment_Generation_Time_ms']),
                'Total_Processing_Time_ms': int(row['Total_Processing_Time_ms']),
                'Summary_Tokens_per_Second': int(row['Summary_Tokens_per_Second']),
                'Assessment_Tokens_per_Second': int(row['Assessment_Tokens_per_Second']),
                'Average_Tokens_per_Second': int(row['Average_Tokens_per_Second']),
                'ROUGE1_Score': float(row['ROUGE1_Score']),
                'ROUGE2_Score': float(row['ROUGE2_Score']),
                'ROUGEL_Score': float(row['ROUGEL_Score']),
                'BLEU_Score': float(row['BLEU_Score']),
                'BERT_Precision': float(row['BERT_Precision']),
                'BERT_Recall': float(row['BERT_Recall']),
                'BERT_F1_Score': float(row['BERT_F1_Score']),
                'Medical_Keyword_Coverage': float(row['Medical_Keyword_Coverage']),
                'Composite_Score': float(row['Composite_Score']),
                'Word_Count': int(row['Word_Count']),
                'Date_Range': row['Date_Range'],
                'Total_Notes': int(row['Total_Notes']),
                'Notes_Analysed': int(row['Notes_Analysed']),
                'Summary_Error': row['Summary_Error'],
                'Rationale_Error': row['Rationale_Error'],
                'Generated_At': row['Generated_At'],
                'Success': bool(row['Success'])
            }
            patient_entry['models'].append(model_entry)

        hierarchical_data.append(patient_entry)

    return {'data': hierarchical_data}


def create_excel_report(df, output_path):
    '''
    Create simple Excel report from DataFrame.
    '''
    try:
        # Save to Excel using pandas
        df.to_excel(output_path, index=False, engine='openpyxl')
        print(f"    Excel report saved: {output_path}")
        return output_path
    except Exception as e:
        print(f"Warning: Could not create Excel file: {e}")
        print("Install openpyxl: pip install openpyxl")
        return None


def main():
    print("\n Step 1: Setting up Hugging Face Inference Endpoint...")
    client_info = setup_huggingface_client()
    if not client_info:
        return

    print("\n Step 2: Loading patient data...")
    try:
        df = pd.read_pickle('../model/notes_with_embeddings.pkl')
        df['CASENOTE_DATE'] = pd.to_datetime(df['CASENOTE_DATE'])
        print(
            f"   Loaded {len(df)} notes for {df['LAS_ID'].nunique()} patients")
    except Exception as e:
        print(f"    Error: {e}")
        return

    all_patient_ids = df['LAS_ID'].unique()[:15]
    print(
        f"\n Step 3: Processing {len(all_patient_ids)} patients with top models...")

    selected_models = get_top_medical_models()
    print(f"   Selected models ({len(selected_models)} total):")
    for model in selected_models:
        provider, model_name = model.split('/')
        print(f"     {provider}: {model_name}")

    all_results = []
    failed_models_tracker = {}

    timing_stats = {
        'summary_times': [],
        'rationale_times': [],
        'total_times': []
    }

    for i, patient_id in enumerate(all_patient_ids, 1):
        print(f"\n   {'='*60}")
        print(f"   Patient {i}/{len(all_patient_ids)}: ID {patient_id}")
        print(f"   {'='*60}")

        context = load_patient_data_smart(df, patient_id, max_notes=12)
        if not context:
            print(f"    No data for patient {patient_id}")
            continue

        print(
            f"    Notes: {context['notes_analysed']}/{context['total_notes']}")
        print(f"    Period: {context['date_range']}")

        patient_results = process_patient_with_selected_models(
            client_info, patient_id, context)
        all_results.extend(patient_results)

        for result in patient_results:
            if not result['Success']:
                model = result['Model']
                if model not in failed_models_tracker:
                    failed_models_tracker[model] = 0
                failed_models_tracker[model] += 1
            else:
                timing_stats['summary_times'].append(
                    result['Summary_Generation_Time_ms'])
                timing_stats['rationale_times'].append(
                    result['Assessment_Generation_Time_ms'])
                timing_stats['total_times'].append(
                    result['Total_Processing_Time_ms'])

        print(f"     Completed patient {patient_id}")

    final_df = pd.DataFrame(all_results)

    column_order = [
        'LAS_ID', 'Model', 'Provider', 'Model_Name',
        'Client_Summary', 'Assessment_Summary',
        'Summary_Generation_Time_ms', 'Assessment_Generation_Time_ms',
        'Total_Processing_Time_ms', 'Summary_Tokens_per_Second',
        'Assessment_Tokens_per_Second', 'Average_Tokens_per_Second',
        'ROUGE1_Score', 'ROUGE2_Score', 'ROUGEL_Score',
        'BLEU_Score', 'BERT_Precision', 'BERT_Recall', 'BERT_F1_Score',
        'Medical_Keyword_Coverage', 'Composite_Score', 'Word_Count',
        'Date_Range', 'Total_Notes', 'Notes_Analysed',
        'Summary_Error', 'Rationale_Error', 'Generated_At', 'Success'
    ]

    existing_columns = [col for col in column_order if col in final_df.columns]
    final_df = final_df[existing_columns]

    # Save CSV
    csv_filename = '../data/summary_outputs/hugging_face_comparative_model_analysis.csv'
    final_df.to_csv(csv_filename, index=False)
    print(f"\n    Saved CSV file: {csv_filename}")
    print(f"   Total rows: {len(final_df)}")

    # Save JSON
    print("\n Step 4: Generating JSON output...")
    json_filename = '../data/summary_outputs/hugging_face_comparative_model_analysis.json'
    hierarchical_json = convert_to_hierarchical_json(final_df)
    with open(json_filename, 'w', encoding='utf-8') as f:
        json.dump(hierarchical_json, f, indent=2, ensure_ascii=False)
    print(f"    Saved JSON file: {json_filename}")

    # Save Excel
    print("\n Step 5: Generating Excel output...")
    xlsx_filename = '../data/summary_outputs/hugging_face_comparative_model_analysis.xlsx'
    excel_report = create_excel_report(final_df, xlsx_filename)
    if excel_report:
        print(f"    Saved Excel file: {excel_report}")

    print(f"\n{'='*70}")
    print("RESULTS SUMMARY")
    print(f"{'='*70}")

    total_attempts = len(final_df)
    successful = final_df['Success'].sum()
    success_rate = (successful / total_attempts) * 100

    print(f"\n  Overall Statistics:")
    print(f"   Total patients: {len(all_patient_ids)}")
    print(f"   Total attempts: {total_attempts}")
    print(f"   Successful: {successful}")
    print(f"   Success rate: {success_rate:.1f}%")

    if timing_stats['summary_times']:
        avg_summary_time = np.mean(timing_stats['summary_times'])
        avg_rationale_time = np.mean(timing_stats['rationale_times'])
        avg_total_time = np.mean(timing_stats['total_times'])

        print(f"\n  Average Response Times:")
        print(f"   Client Summary: {avg_summary_time:.0f} ms")
        print(f"   Assessment Summary: {avg_rationale_time:.0f} ms")
        print(f"   Total Processing: {avg_total_time:.0f} ms")

    if successful > 0:
        print(f"\n  Model Performance:")
        successful_df = final_df[final_df['Success'] == True]
        model_rankings = successful_df.groupby(['Provider', 'Model']).agg({
            'Composite_Score': 'mean',
            'Average_Tokens_per_Second': 'mean'
        }).round(4).sort_values('Composite_Score', ascending=False)

        top_models = model_rankings.head(3)
        for idx, ((provider, model), scores) in enumerate(top_models.iterrows(), 1):
            model_short = model.split('/')[1] if '/' in model else model
            print(f"   {idx}. {model_short} ({provider})")
            print(f"      Quality: {scores['Composite_Score']:.4f}")
            print(
                f"      Speed: {scores['Average_Tokens_per_Second']:.0f} tokens/sec")

    print(f"\n  Output Files:")
    print(f"  - CSV: {csv_filename}")
    print(f"  - JSON: {json_filename}")
    if excel_report:
        print(f"  - Excel: {excel_report}")

    print(f"\n{'='*70}")
    print(" ANALYSIS COMPLETE")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
