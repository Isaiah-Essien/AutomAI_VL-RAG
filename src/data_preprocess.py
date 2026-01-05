import pandas as pd
import re
from datetime import datetime, timedelta

# Load data
df = pd.read_csv('../data/Redacted_Casenotes_v1.csv')

#Rename the columns for easier access with _
df = df.rename(columns={
    'LAS ID': 'LAS_ID',
    'CASENOTE DATE': 'CASENOTE_DATE',
    'CASENOTE DETAILS': 'CASENOTE_DETAILS',
    'CASENOTE TYPE': 'CASENOTE_TYPE'
}) 

#Keep only relevant columns
df = df[['LAS_ID', 'CASENOTE_DATE', 'CASENOTE_DETAILS', 'CASENOTE_TYPE']]
# Convert date column to datetime
df['CASENOTE_DATE'] = pd.to_datetime(df['CASENOTE_DATE'], errors='coerce')

# Drop rows without dates or note details
df = df.dropna(subset=['CASENOTE_DATE', 'CASENOTE_DETAILS'])

# Clean text: remove extra spaces, newlines
df['CASENOTE_DETAILS'] = df['CASENOTE_DETAILS'].apply(lambda x: re.sub(r'\s+', ' ', str(x)).strip())

# # Filter out very short notes
# df = df[df['CASENOTE_DETAILS'].str.split().str.len() > 5]  # e.g., >5 words

# Sort by patient and date
df = df.sort_values(['LAS_ID', 'CASENOTE_DATE'])


# Save cleaned data
df.to_csv('../data/cleaned_patient_notes.csv', index=False)

# Debug: Check data types and sample
print(f"DataFrame columns: {df.columns.tolist()}")
print(f"CASENOTE_DATE type: {type(df['CASENOTE_DATE'].iloc[0])}")
print(f"Sample row: \n{df.iloc[0]}")
