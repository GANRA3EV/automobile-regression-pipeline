import numpy as np
import pandas as pd


def diagnose(data, path):
    numeric = data.select_dtypes(include=np.number)
    profile = pd.DataFrame({'type': data.dtypes.astype(str), 'missing': data.isna().sum(),
                            'unique': data.nunique()})
    q1, q3 = numeric.quantile(0.25), numeric.quantile(0.75)
    iqr = q3 - q1
    outliers = ((numeric.lt(q1 - 1.5 * iqr) | numeric.gt(q3 + 1.5 * iqr)) & (iqr != 0)).sum()
    overview = pd.DataFrame([{'rows': len(data), 'columns': len(data.columns),
                              'duplicate_rows': int(data.duplicated().sum())}])
    with pd.ExcelWriter(path, engine='openpyxl') as writer:
        for name, frame in {'overview': overview, 'profile': profile,
                            'descriptive': numeric.describe().T,
                            'correlation': numeric.corr(), 'outliers': outliers.to_frame('count')}.items():
            frame.to_excel(writer, sheet_name=name)
    return overview.iloc[0].to_dict()
