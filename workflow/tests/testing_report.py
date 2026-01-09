import pandas as pd

df = pd.read_csv('data/summary_outputs/comparative_model_analysis.csv')


#check for nul values
print("Null values in each column:")
print(df.isnull().sum())
