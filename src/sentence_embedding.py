# embedding_generation.py
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
import os
import sys


def main():
    print("=" * 60)
    print("GENERATING EMBEDDINGS FOR PATIENT NOTES")
    print("=" * 60)

    # Step 1: Check if sentence-transformers is installed
    try:
        from sentence_transformers import SentenceTransformer
        print("sentence-transformers package is available")
    except ImportError:
        print("ERROR: sentence-transformers is not installed!")
        print("Please run: pip install sentence-transformers")
        sys.exit(1)

    # Step 2: Load the windowed data
    windowed_data_path = '../data/patient_notes_windows.csv'

    if not os.path.exists(windowed_data_path):
        print(
            f"ERROR: Windowed data file not found at: {windowed_data_path}")
        print("Please run the windowing script first (windowed_notes.py)")
        sys.exit(1)

    print(f"\nLoading windowed data from: {windowed_data_path}")
    df_windows = pd.read_csv(windowed_data_path)

    # Convert date back to datetime
    df_windows['CASENOTE_DATE'] = pd.to_datetime(df_windows['CASENOTE_DATE'])

    print(f"Data loaded successfully")
    print(f"  Shape: {df_windows.shape}")
    print(f"  Unique patients: {df_windows['LAS_ID'].nunique()}")
    print(f"  Total notes: {len(df_windows)}")

    # Step 3: Check for empty notes
    empty_notes = df_windows['CASENOTE_DETAILS'].isna().sum()
    if empty_notes > 0:
        print(f"⚠  Warning: Found {empty_notes} notes with missing details")
        df_windows = df_windows.dropna(subset=['CASENOTE_DETAILS'])
        print(f"  Removed empty notes. New shape: {df_windows.shape}")

    # Step 4: Load the embedding model
    print("\n" + "-" * 60)
    print("LOADING EMBEDDING MODEL")
    print("-" * 60)

    try:
        # Using a lightweight model
        model_name = 'all-MiniLM-L6-v2'
        print(f"Loading model: {model_name}")
        model = SentenceTransformer(model_name)
        print(f" Model loaded successfully")
        print(f"  Model dimension: {model.get_sentence_embedding_dimension()}")
        print(f"  Max sequence length: {model.max_seq_length}")
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Trying alternative model...")
        model = SentenceTransformer('paraphrase-MiniLM-L6-v2')
        print(f"Alternative model loaded")

    # Step 5: Generate embeddings
    print("\n" + "-" * 60)
    print("GENERATING EMBEDDINGS")
    print("-" * 60)

    # Check if embeddings already exist
    embeddings_path = '../data/model/notes_with_embeddings.pkl'
    if os.path.exists(embeddings_path):
        print(f"Embeddings already exist at: {embeddings_path}")
        print("Loading existing embeddings...")
        df_with_embeddings = pd.read_pickle(embeddings_path)
    else:
        print(f"Generating embeddings for {len(df_windows)} notes...")

        # Process in smaller batches to avoid memory issues
        batch_size = 64
        embeddings = []
        total_batches = (len(df_windows) + batch_size - 1) // batch_size

        for i in range(0, len(df_windows), batch_size):
            batch = df_windows.iloc[i:i+batch_size]
            batch_texts = batch['CASENOTE_DETAILS'].astype(str).tolist()

            # Generate embeddings for this batch
            batch_embeddings = model.encode(
                batch_texts,
                show_progress_bar=False,
                convert_to_tensor=False,
                normalize_embeddings=True
            )

            embeddings.extend(batch_embeddings)

            # Progress update
            current_batch = (i // batch_size) + 1
            if current_batch % 5 == 0 or current_batch == total_batches:
                print(f"  Batch {current_batch}/{total_batches} "
                      f"({min(i+batch_size, len(df_windows))}/{len(df_windows)} notes)")

        # Add embeddings to dataframe
        df_with_embeddings = df_windows.copy()
        df_with_embeddings['embedding'] = embeddings

        # Save embeddings
        print(f"\nSaving embeddings to: {embeddings_path}")
        df_with_embeddings.to_pickle(embeddings_path)
        print("Embeddings saved successfully")

        # Also save a sample for quick testing
        sample_path = '../data/model/embeddings_sample.pkl'
        df_with_embeddings.head(50).to_pickle(sample_path)
        print(f"Sample saved to: {sample_path}")

    # Step 6: Display summary
    print("\n" + "=" * 60)
    print("EMBEDDING GENERATION COMPLETE - SUMMARY")
    print("=" * 60)

    print(f"Total notes with embeddings: {len(df_with_embeddings)}")
    print(f"Unique patients: {df_with_embeddings['LAS_ID'].nunique()}")

    # Show embedding dimensions
    if 'embedding' in df_with_embeddings.columns:
        sample_embedding = df_with_embeddings['embedding'].iloc[0]
        print(f"Embedding dimension: {len(sample_embedding)}")

        # Calculate memory usage
        emb_dim = len(sample_embedding)
        total_embeddings = len(df_with_embeddings)
        memory_mb = (total_embeddings * emb_dim * 4) / \
            (1024 * 1024)  # 4 bytes per float32
        print(f"Estimated memory usage: {memory_mb:.2f} MB")

    # Show first few rows
    print(f"\nFirst 3 rows with embeddings:")
    for i in range(min(3, len(df_with_embeddings))):
        row = df_with_embeddings.iloc[i]
        note_preview = str(row['CASENOTE_DETAILS'])[:100] + "..." if len(
            str(row['CASENOTE_DETAILS'])) > 100 else str(row['CASENOTE_DETAILS'])
        print(f"\nRow {i+1}:")
        print(f"  Patient: {row['LAS_ID']}")
        print(f"  Window: {row['Window']}")
        print(f"  Note preview: {note_preview}")
        if 'embedding' in df_with_embeddings.columns:
            print(f"  Embedding shape: {row['embedding'].shape}")

    print("\n" + "=" * 60)
    print("EMBEDDING GENERATION COMPLETE")
    print("=" * 60)
    print("\nNext steps:")
    print("1. Use embeddings for semantic search within patient notes")
    print("2. Create patient summaries using retrieved notes")
    print("3. Classify risk levels using embedded content")


if __name__ == "__main__":
    main()
