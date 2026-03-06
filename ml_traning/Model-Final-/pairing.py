import pandas as pd
import os

if __name__ == '__main__':
    df = pd.read_csv('tabular_dataset.csv')
    imgs = os.listdir('images_dataset')
    ids = set()
    for f in imgs:
        if f.lower().endswith(('.jpg', '.png')):
            try:
                ids.add(int(os.path.splitext(f)[0]))
            except ValueError:
                pass
    paired = df[df['PolicyNumber'].isin(ids)]
    unpaired = df[~df['PolicyNumber'].isin(ids)]
    print('total records', len(df))
    print('total images', len(ids))
    print('paired count', len(paired))
    print('unpaired count', len(unpaired))
    print('first unpaired', unpaired['PolicyNumber'].head().tolist())
    extra = ids - set(df['PolicyNumber'].tolist())
    print('extra image ids not in table', len(extra), list(extra)[:10])
