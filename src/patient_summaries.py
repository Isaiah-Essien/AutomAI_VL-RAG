
import pandas as pd
import numpy as np
from openai import OpenAI
import json
import os
from datetime import datetime
import time
import warnings
warnings.filterwarnings('ignore')

print("=" * 70)
print("GENERATING SUMMARIES USING VERCEL AI GATEWAY")
print("=" * 70)


def setup_vercel_client():
    """Set up Vercel AI Gateway client"""

    # Get API key from environment or config file
    api_key = os.getenv('AI_GATEWAY_API_KEY')

    if not api_key:
        # Try config file
        try:
            with open('../config/vercel_key.txt', 'r') as f:
                api_key = f.read().strip()
        except:
            print(" Vercel AI Gateway API key not found.")
            print("Please either:")
            print("1. Set environment variable: AI_GATEWAY_API_KEY=your_key")
            print("2. Create file: ../config/vercel_key.txt with your key")
            print("3. Enter your key now:")
            api_key = input("Vercel AI Gateway API key: ").strip()

    print(f" API key (first 8 chars): {api_key[:8]}...")

    # Initialize client with Vercel endpoint
    client = OpenAI(
        api_key=api_key,
        base_url='https://ai-gateway.vercel.sh/v1'
    )

    # Test connection
    try:
        # Simple test to verify connection
        test_response = client.chat.completions.create(
            model='openai/gpt-4o-mini',  # Use a reliable model for test
            messages=[
                {"role": "user", "content": "Say 'Connection test successful'"}],
            max_tokens=10
        )

        print(" Connected to Vercel AI Gateway")
        print(f"   Test response: {test_response.choices[0].message.content}")
        return client

    except Exception as e:
        print(f" Connection failed: {e}")
        print("\nCommon Vercel AI Gateway models:")
        print("  - openai/gpt-4o-mini")
        print("  - openai/gpt-4o")
        print("  - openai/gpt-3.5-turbo")
        print("  - openai/gpt-4")
        print("  - anthropic/claude-3-5-sonnet")
        return None


def load_patient_data_smart(df, patient_id, max_notes=15):
    """Smart loading of patient data"""
    patient_df = df[df['LAS_ID'] == patient_id].copy()

    if len(patient_df) == 0:
        return None

    # Sort by date
    patient_df = patient_df.sort_values('CASENOTE_DATE')

    # Select diverse notes
    total = len(patient_df)
    if total > max_notes:
        # Get indices for diverse sampling
        indices = []

        # 40% most recent notes
        recent_count = int(max_notes * 0.4)
        indices.extend(patient_df.tail(recent_count).index.tolist())

        # 40% from middle of timeline
        middle_count = int(max_notes * 0.4)
        middle_start = total // 2 - middle_count // 2
        middle_indices = patient_df.iloc[middle_start:middle_start +
                                         middle_count].index.tolist()
        indices.extend(middle_indices)

        # 20% from beginning
        early_count = max_notes - recent_count - middle_count
        if early_count > 0:
            indices.extend(patient_df.head(early_count).index.tolist())

        # Remove duplicates and get unique indices
        indices = list(set(indices))
        patient_df = patient_df.loc[indices].sort_values('CASENOTE_DATE')

    # Prepare notes
    notes_for_llm = []
    for _, row in patient_df.iterrows():
        note_date = row['CASENOTE_DATE'].strftime('%Y-%m-%d')
        note_type = row.get('CASENOTE_TYPE', 'Note')
        note_content = str(row['CASENOTE_DETAILS'])

        # Clean redactions for natural reading
        note_content = note_content.replace('[REDACTED_NAME]', 'the client')
        note_content = note_content.replace('[REDACTED_SURNAME]', 'the client')
        note_content = note_content.replace('[REDACTED_NUMBERS]', '')
        note_content = note_content.replace('[REDACTED]', '')
        note_content = note_content.replace('[REDACTED_ADDRESS]', 'their home')

        # Truncate very long notes
        if len(note_content) > 500:
            note_content = note_content[:497] + "..."

        notes_for_llm.append(f"{note_date} ({note_type}): {note_content}")

    # Context
    start_date = patient_df['CASENOTE_DATE'].min().strftime('%Y-%m-%d')
    end_date = patient_df['CASENOTE_DATE'].max().strftime('%Y-%m-%d')

    return {
        'patient_id': patient_id,
        'date_range': f"{start_date} to {end_date}",
        'total_notes': len(df[df['LAS_ID'] == patient_id]),
        'notes_analyzed': len(patient_df),
        'all_notes': '\n'.join(notes_for_llm)
    }


def generate_summary_with_vercel(client, patient_context, model='openai/gpt-4o-mini'):
    """Generate summary using Vercel AI Gateway"""

    system_prompt = """You are an experienced UK social worker writing concise client summaries. 
Write in natural, flowing English. Use person-centered language focusing on strengths.
Base your summary ONLY on the provided notes - do not invent details."""

    user_prompt = f"""Create a 150-200 word professional summary of this client's care journey.

CLIENT INFO:
- Patient ID: {patient_context['patient_id']}
- Time period: {patient_context['date_range']}
- Total notes in record: {patient_context['total_notes']}

CASE NOTES:
{patient_context['all_notes']}

STRUCTURE YOUR SUMMARY AS:
1. Current living situation and care arrangements
2. Key health conditions and care needs mentioned
3. Support received and any changes over time
4. Risks or concerns documented
5. Client's strengths and preferences when mentioned

Write in a compassionate, professional tone suitable for social work colleagues.
Use "the client" when referring to the person (names are redacted)."""

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            max_tokens=400,
            temperature=0.4,
            top_p=0.9
        )

        summary = response.choices[0].message.content.strip()
        return summary, model

    except Exception as e:
        print(f"     API Error with {model}: {e}")

        # Try fallback model
        if model != 'openai/gpt-3.5-turbo':
            print(f"     Trying fallback model: openai/gpt-3.5-turbo")
            try:
                response = client.chat.completions.create(
                    model='openai/gpt-3.5-turbo',
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt}
                    ],
                    max_tokens=350,
                    temperature=0.4
                )
                summary = response.choices[0].message.content.strip()
                return summary, 'openai/gpt-3.5-turbo (fallback)'
            except Exception as e2:
                print(f"    Fallback also failed: {e2}")

        return None, None


def generate_rationale_with_vercel(client, summary, model='openai/gpt-4o-mini'):
    """Generate care rationale"""

    prompt = f"""Based on this client summary, provide a one-sentence professional assessment.

Summary: {summary}

Assessment (be specific and evidence-based):"""

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=100,
            temperature=0.2
        )

        return response.choices[0].message.content.strip()

    except Exception as e:
        print(f"    Rationale generation error: {e}")
        return "Requires ongoing support based on documented needs."


def main():
    print("\n Step 1: Setting up Vercel AI Gateway...")
    client = setup_vercel_client()
    if not client:
        return

    print("\n Step 2: Loading patient data...")
    try:
        df = pd.read_pickle('../data/model/notes_with_embeddings.pkl')
        df['CASENOTE_DATE'] = pd.to_datetime(df['CASENOTE_DATE'])
        print(
            f"   Loaded {len(df)} notes for {df['LAS_ID'].nunique()} patients")
    except Exception as e:
        print(f"    Error: {e}")
        return

    print("\n Step 3: Generating summaries...")

    # Model selection - choose what I  want to use
    print("\n Available models via Vercel:")
    print("   1. openai/gpt-4o-mini (recommended - fast, cheap, good quality)")
    print("   2. openai/gpt-4o (better quality)")
    print("   3. openai/gpt-3.5-turbo (fastest, cheapest)")
    print("   4. openai/gpt-4 (high quality)")
    print("   5. anthropic/claude-3-5-sonnet (excellent for narrative)")

    model_choice = input("\nEnter model number (1-5, default=1): ").strip()

    model_map = {
        '1': 'openai/gpt-4o-mini',
        '2': 'openai/gpt-4o',
        '3': 'openai/gpt-3.5-turbo',
        '4': 'openai/gpt-4',
        '5': 'anthropic/claude-3-5-sonnet'
    }

    selected_model = model_map.get(model_choice, 'openai/gpt-4o-mini')
    print(f"    Selected model: {selected_model}")

    # Start with 1 patient for testing
    patient_ids = df['LAS_ID'].unique()[:1]# change the number for any number of patiest you awant
    results = []

    for i, patient_id in enumerate(patient_ids, 1):
        print(f"\n   👤 Patient {i}/{len(patient_ids)}: ID {patient_id}")
        print("   " + "-" * 50)

        # Load data
        context = load_patient_data_smart(df, patient_id, max_notes=12)
        if not context:
            print("    No data for this patient")
            continue

        print(
            f"    Notes selected: {context['notes_analyzed']}/{context['total_notes']}")
        print(f"    Period: {context['date_range']}")

        # Generate summary
        print(f"    Generating summary with {selected_model}...")
        summary, used_model = generate_summary_with_vercel(
            client, context, selected_model)

        if summary:
            print(f"    Summary generated ({len(summary)} characters)")
            print(f"     Model used: {used_model}")

            # Generate rationale
            rationale = generate_rationale_with_vercel(
                client, summary, 'openai/gpt-4o-mini')

            # Save result
            result = {
                'patient_id': patient_id,
                'date_range': context['date_range'],
                'total_notes': context['total_notes'],
                'notes_analyzed': context['notes_analyzed'],
                'model_used': used_model,
                'summary': summary,
                'rationale': rationale,
                'generated_at': datetime.now().isoformat()
            }
            results.append(result)

            # Display
            print("\n   " + "=" * 60)
            print("    GENERATED SUMMARY:")
            print("   " + "=" * 60)
            print(f"\n{summary}\n")
            print("   " + "-" * 60)
            print(f"    Key Assessment: {rationale}")
            print("   " + "=" * 60)

            # Save progress
            with open('../data/patient_summaries_vercel.json', 'w') as f:
                json.dump(results, f, indent=2, default=str)

            # Brief pause
            time.sleep(0.5)
        else:
            print("    Failed to generate summary")

    print("\n" + "=" * 70)
    print(" RESULTS SUMMARY")
    print("=" * 70)

    if results:
        print(f"\n Successfully generated {len(results)} patient summaries")
        print(f" Saved to: ../data/patient_summaries_vercel.json")

        # Also save as CSV
        csv_data = []
        for r in results:
            csv_data.append({
                'LAS_ID': r['patient_id'],
                'Date_Range': r['date_range'],
                'Total_Notes': r['total_notes'],
                'Notes_Analyzed': r['notes_analyzed'],
                'Model_Used': r['model_used'],
                'Summary': r['summary'],
                'Assessment': r['rationale']
            })

        csv_df = pd.DataFrame(csv_data)
        csv_df.to_csv('../data/summary_outputs/patient_summaries_vercel.csv', index=False)
        print(f" CSV saved to: ../data/summary_outputs/patient_summaries_vercel.csv")

        print(
            f"\n To process all patients, change '[:1]' to '[:]' on line 160")

    else:
        print("\n No summaries were generated")

    print("\n" + "=" * 70)
    print(" Tip: For best results, try 'openai/gpt-4o' or 'anthropic/claude-3-5-sonnet'")
    print("       Both are excellent for narrative summaries.")
    print("=" * 70)


if __name__ == "__main__":
    main()
