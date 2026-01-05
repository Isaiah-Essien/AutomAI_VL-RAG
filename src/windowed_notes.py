import pandas as pd
import numpy as np

# Load cleaned data
df = pd.read_csv('../data/cleaned_patient_notes.csv')
print(f"Data loaded. Shape: {df.shape}")
print(f"Unique patients: {df['LAS_ID'].nunique()}")

# Ensure CASENOTE_DATE is datetime (it already is based on your output)
df['CASENOTE_DATE'] = pd.to_datetime(df['CASENOTE_DATE'], errors='coerce')

# Check for NaT values
nat_count = df['CASENOTE_DATE'].isna().sum()
if nat_count > 0:
    print(f"Warning: {nat_count} rows have invalid dates and will be dropped")
    df = df.dropna(subset=['CASENOTE_DATE'])
    print(f"Data shape after dropping NaT: {df.shape}")

# Define a function to assign 6-month window labels


def get_window(date, start_date):
    '''start_date is the patient's first note date'''
    try:
        months_diff = (date.year - start_date.year) * \
            12 + (date.month - start_date.month)
        window_num = months_diff // 6  # 0, 1, 2, ...
        return f"Window_{window_num:02d}"  # Pad with zeros for better sorting
    except Exception as e:
        print(
            f"Error in get_window: date={date}, start_date={start_date}, error={e}")
        return "Window_00"


# Apply grouping with debugging
windows = []
patient_count = 0

for patient, group in df.groupby('LAS_ID'):
    patient_count += 1
    print(f"\nProcessing patient {patient_count}: LAS_ID = {patient}")
    print(f"  Number of notes: {len(group)}")

    # Sort by date
    group = group.sort_values('CASENOTE_DATE')

    # Get date range
    start_date = group['CASENOTE_DATE'].min()
    end_date = group['CASENOTE_DATE'].max()
    print(f"  Date range: {start_date.date()} to {end_date.date()}")
    print(f"  Total span: {(end_date - start_date).days} days")

    # Debug: Check data types
    print(f"  First date type: {type(group['CASENOTE_DATE'].iloc[0])}")
    print(f"  Start date type: {type(start_date)}")

    # Apply window function
    group['Window'] = group['CASENOTE_DATE'].apply(
        lambda d: get_window(d, start_date))

    # Count windows
    unique_windows = group['Window'].nunique()
    print(f"  Unique 6-month windows: {unique_windows}")

    windows.append(group)

# Combine all groups
df_windows = pd.concat(windows, ignore_index=True)

# Sort by patient and date for better organization
df_windows = df_windows.sort_values(['LAS_ID', 'CASENOTE_DATE'])

# Display summary
print(f"\n{'='*50}")
print("WINDOWING SUMMARY:")
print(f"{'='*50}")
print(f"Total rows: {len(df_windows)}")
print(f"Unique patients: {df_windows['LAS_ID'].nunique()}")
print(f"Unique windows per patient:")
window_counts = df_windows.groupby('LAS_ID')['Window'].nunique()
print(window_counts.describe())

# Check for any window issues
print(f"\nSample of window assignments (first 5 rows):")
print(df_windows[['LAS_ID', 'CASENOTE_DATE', 'Window']].head())

# Save windowed data
output_path = '../data/patient_notes_windows.csv'
df_windows.to_csv(output_path, index=False)
print(f"\nWindowed data saved to: {output_path}")

# Also save a summary file
summary = df_windows.groupby(['LAS_ID', 'Window']).agg({
    'CASENOTE_DATE': ['min', 'max', 'count'],
    'CASENOTE_TYPE': 'nunique'
}).reset_index()
summary.columns = ['LAS_ID', 'Window', 'Window_Start',
                   'Window_End', 'Note_Count', 'Unique_Note_Types']
summary.to_csv('../data/window_summary.csv', index=False)
print("Window summary saved to: ../data/window_summary.csv")
