import pandas as pd

df = pd.read_csv('tabular_dataset.csv')
print(df.columns.tolist())
print(df.head())