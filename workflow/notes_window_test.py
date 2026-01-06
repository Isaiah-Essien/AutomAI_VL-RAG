
import pandas as pd
import numpy as np

print("Analyzing window note distribution...")

# Load the windowed data
df = pd.read_csv('../data/patient_notes_windows.csv')
df['CASENOTE_DATE'] = pd.to_datetime(df['CASENOTE_DATE'])

# Group by patient and window to count notes
window_counts = df.groupby(['LAS_ID', 'Window']).size().reset_index(name='note_count')

print(f"\nTotal patients: {df['LAS_ID'].nunique()}")
print(f"Total windows: {len(window_counts)}")
print(f"Total notes: {len(df)}")

# Statistics
print(f"\n WINDOW SIZE STATISTICS:")
print(f"Mean notes per window: {window_counts['note_count'].mean():.1f}")
print(f"Median notes per window: {window_counts['note_count'].median():.1f}")
print(f"Minimum notes per window: {window_counts['note_count'].min()}")
print(f"Maximum notes per window: {window_counts['note_count'].max()}")

# Distribution
print(f"\n DISTRIBUTION:")
percentiles = [25, 50, 75, 90, 95, 99, 100]
for p in percentiles:
    value = window_counts['note_count'].quantile(p/100)
    print(f"{p}th percentile: {value:.1f} notes")

# Show some examples
print(f"\n EXAMPLES:")
# Get windows with many notes
top_windows = window_counts.nlargest(5, 'note_count')
print("Top 5 windows with most notes:")
for _, row in top_windows.iterrows():
    patient = row['LAS_ID']
    window = row['Window']
    count = row['note_count']
    print(f"  Patient {patient}, {window}: {count} notes")

# Show distribution of window sizes
print(f"\n WINDOW SIZE CATEGORIES:")
bins = [0, 1, 5, 10, 20, 50, 100, 500, 1000]
labels = ['1', '2-5', '6-10', '11-20', '21-50', '51-100', '101-500', '501+']

window_counts['size_category'] = pd.cut(window_counts['note_count'], bins=bins, labels=labels, right=False)

category_counts = window_counts['size_category'].value_counts().sort_index()
for category, count in category_counts.items():
    percentage = (count / len(window_counts)) * 100
    print(f"{category}: {count} windows ({percentage:.1f}%)")