import pandas as pd
import numpy as np
import json
from datetime import datetime
import math
import warnings
warnings.filterwarnings('ignore')

print("=" * 70)
print("UNIVERSAL RISK CLASSIFICATION SYSTEM")
print("Adaptive for 1 note up to millions of notes per window")
print("=" * 70)


def load_data():
    """Load the embedded notes data"""
    try:
        df = pd.read_pickle('../data/model/notes_with_embeddings.pkl')
        df['CASENOTE_DATE'] = pd.to_datetime(df['CASENOTE_DATE'])
        print(
            f" Loaded {len(df)} notes for {df['LAS_ID'].nunique()} patients")
        return df
    except FileNotFoundError:
        print(" Embeddings file not found.")
        return None


def adaptive_note_selection(window_notes, max_tokens_estimate=3000):
    """
    Universal adaptive note selection - MORE GENEROUS VERSION
    Works for 1 note to millions of notes with increased sampling
    """
    if len(window_notes) == 0:
        return "No notes available for this period."

    # Sort chronologically
    window_notes = window_notes.sort_values('CASENOTE_DATE')
    total_notes = len(window_notes)

    # INCREASED TARGET CALCULATION - 20-30% more notes than before
    # Principle: More generous logarithmic scaling

    # 1. Calculate base target using MORE GENEROUS logarithmic scaling
    # New: log10(n) * 4 + 2 (33% increase in coefficient + baseline)
    base_target = int(math.log(total_notes + 1, 10) * 4) + 2

    # 2. Adjust for very small windows - USE ALL OR MOST
    if total_notes <= 3:
        # For 1-3 notes, use all of them
        target_notes = total_notes
        strategy = f"Using all {total_notes} notes"

    # 3. Adjust for small-moderate windows - HIGHER PERCENTAGE
    elif total_notes <= 20:
        # For small windows, use 80-95% of notes (increased from 70-85%)
        # Scales from 95% at 3 notes to 80% at 20 notes
        percentage = 0.95 - (0.15 * ((total_notes - 3) / 17))
        target_notes = max(3, int(total_notes * percentage))
        strategy = f"Using {percentage:.0%} of notes ({target_notes}/{total_notes})"

    # 4. Adjust for moderate windows - INCREASED SAMPLING
    elif total_notes <= 100:
        # For moderate windows, use 50-75% of notes (increased from 40-70%)
        # Scales from 75% at 20 notes to 50% at 100 notes
        percentage = 0.75 - (0.25 * ((total_notes - 20) / 80))
        target_notes = max(10, int(total_notes * percentage))
        strategy = f"Using {percentage:.0%} of notes ({target_notes}/{total_notes})"

    # 5. Adjust for large windows - MORE NOTES
    elif total_notes <= 1000:
        # For large windows, use 25-40% of notes (increased from 20-30%)
        percentage = 0.40 - (0.15 * ((total_notes - 100) / 900))
        target_notes = max(25, int(total_notes * percentage))
        strategy = f"Using {percentage:.0%} of notes ({target_notes}/{total_notes})"

    # 6. For very large windows - INCREASED LOGARITHMIC TARGET
    else:
        # Ensure we have enough for meaningful analysis
        min_target = 50  # Increased from 30
        max_target = 200  # Increased from 100 - MORE NOTES FOR LARGE WINDOWS

        # Use power law for better scaling: n^0.6 instead of log(n)
        power_target = int(total_notes ** 0.6)

        # Take the larger of power target and logarithmic target
        log_target = int(math.log(total_notes + 1, 10) * 6) + 10
        target_notes = max(power_target, log_target)

        # Apply bounds
        target_notes = min(max(target_notes, min_target),
                           max_target, total_notes)
        strategy = f"Power-law sampling: {target_notes} notes from {total_notes} total"

    # Select notes using universal algorithm
    selected_indices = universal_sampling_algorithm(window_notes, target_notes)
    selected_notes = window_notes.iloc[selected_indices].sort_values(
        'CASENOTE_DATE')

    # Create context about the selection
    selection_metadata = {
        'total_notes': total_notes,
        'selected_notes': len(selected_notes),
        'strategy': strategy,
        'date_range': f"{selected_notes['CASENOTE_DATE'].min().date()} to {selected_notes['CASENOTE_DATE'].max().date()}",
        'coverage_percentage': (len(selected_notes) / total_notes * 100) if total_notes > 0 else 0
    }

    return selected_notes, selection_metadata


def universal_sampling_algorithm(notes_df, target_notes):
    """
    Universal sampling algorithm that works for any window size
    Ensures temporal coverage and content diversity
    """
    total = len(notes_df)
    indices = set()

    # PHASE 1: ESSENTIAL TEMPORAL POINTS
    # Always include first and last notes (if they exist)
    if total > 0:
        indices.add(0)  # First note

    if total > 1:
        indices.add(total - 1)  # Last note

    # Include middle point for windows with > 2 notes
    if total > 2:
        indices.add(total // 2)

    # PHASE 2: STRATIFIED TEMPORAL SAMPLING
    # Divide timeline into segments and sample from each
    if target_notes > len(indices):
        segments_to_sample = target_notes - len(indices)

        # Create evenly distributed positions
        for i in range(segments_to_sample):
            # Calculate position as a fraction of total (avoiding extremes)
            fraction = (i + 1) / (segments_to_sample + 2)
            position = int(fraction * (total - 2)) + \
                1  # +1 to avoid first note

            if 0 <= position < total:
                indices.add(position)

    # PHASE 3: CONTENT-BASED ENRICHMENT
    # If we have content metrics, use them to improve selection
    if target_notes > len(indices) and total > 10:
        remaining = target_notes - len(indices)

        # Strategy A: Use word count as proxy for content richness
        try:
            notes_df['word_count'] = notes_df['CASENOTE_DETAILS'].apply(
                lambda x: len(str(x).split()))
            longest_indices = notes_df.nlargest(
                min(remaining * 2, total), 'word_count').index

            for idx in longest_indices:
                if len(indices) >= target_notes:
                    break
                pos = notes_df.index.get_loc(idx)
                indices.add(pos)
        except:
            pass  # Skip if word count calculation fails

    # PHASE 4: SEMANTIC DIVERSITY (if embeddings available)
    if target_notes > len(indices) and 'embedding' in notes_df.columns and total > 20:
        remaining = target_notes - len(indices)

        try:
            # Get embeddings for diversity sampling
            embeddings = np.array(notes_df['embedding'].tolist())

            # Start with already selected embeddings
            selected_embeddings = embeddings[list(indices)] if indices else []

            # Add diverse notes
            for _ in range(remaining):
                if len(selected_embeddings) == 0:
                    # If no embeddings selected yet, pick a random one
                    new_idx = np.random.randint(0, total)
                else:
                    # Find note farthest from already selected ones
                    distances = []
                    for i in range(total):
                        if i not in indices:
                            # Calculate average distance to all selected embeddings
                            if len(selected_embeddings) > 0:
                                dist = np.mean(
                                    [np.linalg.norm(embeddings[i] - emb) for emb in selected_embeddings])
                                distances.append((i, dist))

                    if distances:
                        # Pick note with maximum average distance (most different)
                        new_idx = max(distances, key=lambda x: x[1])[0]
                    else:
                        break

                indices.add(new_idx)
                if len(indices) >= target_notes:
                    break
        except:
            pass  # Skip if embedding diversity fails

    # PHASE 5: FILL ANY REMAINING SLOTS
    # If we still need more notes, take evenly spaced ones
    if target_notes > len(indices):
        remaining = target_notes - len(indices)
        for i in range(remaining):
            position = int((i / remaining) * total)
            indices.add(position)

    # Return sorted indices
    return sorted(indices)[:target_notes]


def format_notes_for_llm(selected_notes, metadata):
    """Format selected notes with context for LLM"""

    # Create informative header
    header = f"""ANALYSIS CONTEXT:
- Time Period: {metadata['date_range']}
- Total notes in period: {metadata['total_notes']}
- Notes analyzed: {metadata['selected_notes']} ({metadata['coverage_percentage']:.1f}%)
- Selection strategy: {metadata['strategy']}

SELECTED CASENOTES (chronological order):
"""

    # Format each note
    notes_text = []
    for idx, row in selected_notes.iterrows():
        date_str = row['CASENOTE_DATE'].strftime('%Y-%m-%d')
        note_type = row.get('CASENOTE_TYPE', 'Note')
        content = str(row['CASENOTE_DETAILS'])

        # Clean redactions
        replacements = {
            '[REDACTED_NAME]': 'the client',
            '[REDACTED_SURNAME]': 'the client',
            '[REDACTED_NUMBERS]': '',
            '[REDACTED]': '',
            '[REDACTED_ADDRESS]': 'their residence',
            '[REDACTED_NAME],': 'the client,',
            '[REDACTED_NAME].': 'the client.'
        }

        for old, new in replacements.items():
            content = content.replace(old, new)

        # Adaptive truncation based on note length
        words = content.split()
        if len(words) > 150:
            # Very long note: summarize
            content = ' '.join(
                words[:80]) + f" ... [summary of {len(words)-160} additional words] ... " + ' '.join(words[-80:])
        elif len(words) > 80:
            # Long note: moderate truncation
            content = ' '.join(words[:50]) + " ... " + ' '.join(words[-30:])

        notes_text.append(f"{date_str} ({note_type}): {content}")

    return header + "\n".join(notes_text)


def classify_risk_with_llm(client, notes_context, model='openai/gpt-4o-mini'):
    """Universal risk classification with LLM"""

    system_prompt = """You are a clinical risk assessment specialist analyzing patient casenotes.
Your task is to classify risk level for each 6-month period.

RISK LEVEL DEFINITIONS:
- HIGH: Likely needs long-term residential/nursing care and or constant care. Frequent Visits to the clinic or frequent visits from a care giver and more than one reported health condition. Indicators: severe decline, safety concerns, complex needs requiring 24/7 supervision, injury, falls, attacks.
- MEDIUM: Likely needs home support/care package. Indicators: requires regular assistance but can remain at home with support.
- LOW: Likely needs minimal/low-level support. Indicators: mostly independent, stable with occasional monitoring.

Provide classification based SOLELY on evidence in the notes."""

    user_prompt = f"""RISK CLASSIFICATION TASK

Analyze the casenotes below and classify the overall risk level for this 6-month period.

{notes_context}

RESPONSE FORMAT (must follow exactly):
RISK_LEVEL: [HIGH/MEDIUM/LOW]
RATIONALE: [One concise sentence with specific evidence from the notes above]"""

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            max_tokens=200,
            temperature=0.1,
            top_p=0.9
        )

        result = response.choices[0].message.content.strip()

        # Parse response
        risk_level = "Medium"  # Default/conservative
        rationale = "Based on analysis of available casenotes"

        lines = result.split('\n')
        for line in lines:
            line = line.strip()
            if line.upper().startswith('RISK_LEVEL:'):
                level_text = line[11:].strip().upper()
                if 'HIGH' in level_text:
                    risk_level = 'High'
                elif 'MEDIUM' in level_text:
                    risk_level = 'Medium'
                elif 'LOW' in level_text:
                    risk_level = 'Low'
            elif line.upper().startswith('RATIONALE:'):
                rationale = line[10:].strip()

        return risk_level, rationale

    except Exception as e:
        return "Error", f"Classification failed: {str(e)}"


def analyze_patient_universal(client, df, patient_id, model='openai/gpt-4o-mini'):
    """Complete risk analysis for a patient - universal scale"""

    patient_df = df[df['LAS_ID'] == patient_id]
    if len(patient_df) == 0:
        return None

    print(f"\nAnalyzing Patient {patient_id}")
    print(f"Total notes: {len(patient_df)}")
    print(f"Windows: {patient_df['Window'].nunique()}")

    window_analyses = {}
    windows = sorted(patient_df['Window'].unique())

    for window in windows:
        window_notes = patient_df[patient_df['Window'] == window]
        total_in_window = len(window_notes)

        print(f"  Window {window}: {total_in_window} notes", end="")

        # Adaptive note selection
        selected_notes, metadata = adaptive_note_selection(window_notes)
        notes_context = format_notes_for_llm(selected_notes, metadata)

        # Classify with LLM
        risk_level, rationale = classify_risk_with_llm(
            client, notes_context, model)

        window_analyses[window] = {
            'risk_level': risk_level,
            'rationale': rationale,
            'total_notes': total_in_window,
            'notes_analyzed': metadata['selected_notes'],
            'selection_strategy': metadata['strategy'],
            'date_range': metadata['date_range'],
            'coverage_percentage': metadata['coverage_percentage']
        }

        print(f" → {risk_level} risk")

        # Rate limiting
        import time
        time.sleep(0.3)

    # Calculate overall risk (10-year aggregation)
    risk_levels = [w['risk_level'] for w in window_analyses.values()]

    # Conservative aggregation: Any High → Overall High, Any Medium → Overall Medium, else Low
    if 'High' in risk_levels:
        overall_risk = 'High'
        high_count = risk_levels.count('High')
        rationale = f"Overall High Risk: {high_count} high-risk period(s) identified"
    elif 'Medium' in risk_levels:
        overall_risk = 'Medium'
        medium_count = risk_levels.count('Medium')
        rationale = f"Overall Medium Risk: {medium_count} period(s) requiring home support"
    else:
        overall_risk = 'Low'
        rationale = "Overall Low Risk: Consistently low risk across all periods"

    return {
        'patient_id': patient_id,
        'total_notes': len(patient_df),
        'total_windows': len(windows),
        'date_range': f"{patient_df['CASENOTE_DATE'].min().date()} to {patient_df['CASENOTE_DATE'].max().date()}",
        'window_analyses': window_analyses,
        'overall_risk': overall_risk,
        'overall_rationale': rationale,
        'risk_distribution': {
            'High': risk_levels.count('High'),
            'Medium': risk_levels.count('Medium'),
            'Low': risk_levels.count('Low'),
            'Error': risk_levels.count('Error')
        }
    }


def main():
    print("\n UNIVERSAL RISK CLASSIFICATION SYSTEM")
    print("   Scales from 1 note to millions of notes per window")

    # Setup
    from openai import OpenAI
    import os

    api_key = os.getenv('AI_GATEWAY_API_KEY')
    if not api_key:
        print("Set AI_GATEWAY_API_KEY environment variable")
        return

    client = OpenAI(api_key=api_key,
                    base_url='https://ai-gateway.vercel.sh/v1')

    # Load data
    df = load_data()
    if df is None:
        return

    # Model selection
    print("\n MODEL SELECTION:")
    models = {
        '1': 'openai/gpt-4o-mini',
        '2': 'openai/gpt-4o',
        '3': 'openai/gpt-3.5-turbo',
        '4': 'anthropic/claude-3-5-sonnet'
    }

    for key, model in models.items():
        print(f"  {key}. {model}")

    choice = input("\nSelect model (1-4, default=1): ").strip()
    model = models.get(choice, 'openai/gpt-4o-mini')
    print(f"Using: {model}")

    # Patient selection
    patient_ids = df['LAS_ID'].unique()[2:3]  # Start with 1 for testing
    print(f"\n Analyzing {len(patient_ids)} patient(s)")

    results = []

    for patient_id in patient_ids:
        result = analyze_patient_universal(client, df, patient_id, model)
        if result:
            results.append(result)

            # Display summary
            print(f"\n PATIENT {patient_id} ANALYSIS COMPLETE")
            print(f"   Overall Risk: {result['overall_risk']}")
            print(f"   Windows Analyzed: {result['total_windows']}")
            print(f"   Risk Distribution: {result['risk_distribution']}")

    # Save results
    if results:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"../data/risk_outputs/universal_risk_analysis_{timestamp}.json"

        with open(filename, 'w') as f:
            json.dump(results, f, indent=2, default=str)

        print(f"\n Results saved to: {filename}")

        # Create summary CSV
        summary_data = []
        for r in results:
            summary_data.append({
                'patient_id': r['patient_id'],
                'total_notes': r['total_notes'],
                'total_windows': r['total_windows'],
                'overall_risk': r['overall_risk'],
                'high_periods': r['risk_distribution']['High'],
                'medium_periods': r['risk_distribution']['Medium'],
                'low_periods': r['risk_distribution']['Low']
            })

        csv_filename = f"../data/risk_outputs/universal_risk_summary_{timestamp}.csv"
        pd.DataFrame(summary_data).to_csv(csv_filename, index=False)
        print(f"Summary saved to: {csv_filename}")

    print("\n" + "=" * 70)
    print(" UNIVERSAL SYSTEM READY")
    print("=" * 70)
    print("\nTo analyze more patients, change line 330:")
    print(
        "  patient_ids = df['LAS_ID'].unique()[:1]  →  patient_ids = df['LAS_ID'].unique()")


if __name__ == "__main__":
    main()
