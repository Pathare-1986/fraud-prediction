import pandas as pd

if __name__ == '__main__':
    df = pd.read_csv('tabular_dataset.csv')
    print('shape', df.shape)
    print('duplicates', df.duplicated().sum())
    print('missing\n', df.isna().sum())
    print('fraud distribution\n', df['FraudFound_P'].value_counts())
    print('age zero count', (df['Age']==0).sum())
    print('PolicyNumber unique', df['PolicyNumber'].nunique())
    print('RepNumber unique', df['RepNumber'].nunique())
    print('dtypes\n', df.dtypes)
    # unique values for object columns (limit to first 20)
    for col in df.select_dtypes(include=['object']).columns:
        vals = df[col].unique()
        print(f"\n{col} unique ({len(vals)}):", vals[:20])
    # check duplicates by PolicyNumber or others
    print('\nPolicyNumber duplicates', df['PolicyNumber'].duplicated().sum())    # numeric distribution summaries
    print('\nNumeric describe\n', df.select_dtypes(include=['int64','float']).describe())
    # baseline dummy classifier metrics
    # majority-class accuracy and theoretical PR-AUC equal to positive class rate
    from sklearn.metrics import precision_recall_curve, auc
    y = df['FraudFound_P']
    majority = y.mode()[0]
    acc = (y == majority).mean()
    print(f"\nmajority class '{majority}' accuracy {acc:.4f}")
    # correct PR-AUC for dummy: simply the prevalence of the positive class
    pos_rate = y.mean()
    print(f"dummy PR-AUC (positive rate) {pos_rate:.4f}")
    # if you want to compute using precision_recall_curve, feed constant score equal to pos_rate
    precision, recall, _ = precision_recall_curve(y, [pos_rate]*len(y))
    pr_auc = auc(recall, precision)
    print(f"dummy PR-AUC (via curve) {pr_auc:.4f}")
    # outlier detection for numeric using IQR
    print('\nOutlier counts (IQR method)')
    num = df.select_dtypes(include=['int64','float'])
    for col in num.columns:
        Q1 = num[col].quantile(0.25)
        Q3 = num[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        count = ((num[col] < lower) | (num[col] > upper)).sum()
        if count>0:
            print(f"{col}: {count} outliers")
    # label noise: duplicates with conflicting fraud labels
    dup = df[df.duplicated(subset=[col for col in df.columns if col!='FraudFound_P'], keep=False)]
    noise = dup.groupby(list(df.columns.drop('FraudFound_P')))['FraudFound_P'].nunique()
    noise = noise[noise>1]
    print('\nconflicting labels count', len(noise))
    # feature distribution by class for a few candidates
    print('\nClass-conditional counts for Fault:')
    print(pd.crosstab(df['Fault'], df['FraudFound_P'], normalize='index'))
    for col in ['VehiclePrice','AgeOfVehicle','AgeOfPolicyHolder']:
        if col in df.columns:
            print(f"\n{col} value counts by class")
            print(df.groupby('FraudFound_P')[col].value_counts(normalize=True))
    # simple out-of-domain checks
    if 'Age' in df.columns:
        print('Age min/max', df['Age'].min(), df['Age'].max())
    if 'Year' in df.columns:
        print('Year min/max', df['Year'].min(), df['Year'].max())

