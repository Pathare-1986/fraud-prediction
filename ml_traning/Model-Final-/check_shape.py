import pandas as pd
df = pd.read_csv('tabular_dataset.csv')
print(f'Original shape: {df.shape}')
filtered = df[df['Age']!=0]
print(f'After filtering Age==0: {filtered.shape}')
print(f'Rows dropped: {df.shape[0] - filtered.shape[0]}')