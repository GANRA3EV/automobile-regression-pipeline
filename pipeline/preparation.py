import pandas as pd
import numpy as np
import re

from scipy.stats import boxcox
from scipy.signal import find_peaks

from sklearn.preprocessing import QuantileTransformer
from sklearn.preprocessing import StandardScaler


def normalize_name(value):
    value = re.sub('[^0-9a-zA-Zа-яА-Я_]+', '_', str(value).strip().lower())
    return re.sub('_+', '_', value).strip('_')


def prepare_data(data):
    df = data.copy()
    target_col = 'Price_in_thousands'
    id_cols = []
    feature_cols_keep = []
    feature_cols_drop = ['Model', 'Sales_in_thousands', '__year_resale_value', 'Latest_Launch']
    df.columns = [normalize_name(c) for c in df.columns]
    _seen = {}
    _new = []
    for c in df.columns:
        if c not in _seen:
            _seen[c] = 0
            _new.append(c)
        else:
            _seen[c] += 1
            _new.append(f'{c}.{_seen[c]}')
    df.columns = _new
    target_col = normalize_name(target_col)
    id_cols = [normalize_name(c) for c in id_cols]
    feature_cols_keep = [normalize_name(c) for c in feature_cols_keep]
    feature_cols_drop = [normalize_name(c) for c in feature_cols_drop]
    if target_col not in df.columns:
        raise ValueError(f'Столбец target_col="{target_col}" не найден в данных.')
    _ids_exist = [c for c in id_cols if c in df.columns]
    if _ids_exist:
        df = df.drop(columns=_ids_exist)
        print('Удалены ID-столбцы:', _ids_exist)
    candidate_feature_cols = [c for c in df.columns if c != target_col]
    if len(feature_cols_keep) > 0:
        _missing_keep = [c for c in feature_cols_keep if c not in candidate_feature_cols]
        if _missing_keep:
            print('Предупреждение (keep): не найдены и будут пропущены:', _missing_keep)
        feature_cols = [c for c in feature_cols_keep if c in candidate_feature_cols]
    else:
        _missing_drop = [c for c in feature_cols_drop if c not in candidate_feature_cols]
        if _missing_drop:
            print('Предупреждение (drop): не найдены и не могут быть исключены:', _missing_drop)
        feature_cols = [c for c in candidate_feature_cols if c not in feature_cols_drop]
    print('Итоговый список признаков (до преобразований):', feature_cols)
    _mask_y_na = df[target_col].isna()
    _n_drop_y = int(_mask_y_na.sum())
    if _n_drop_y > 0:
        print(f'Удаляю {_n_drop_y} строк(и) с NaN в целевой переменной.')
        df = df.loc[~_mask_y_na].reset_index(drop=True)
    else:
        print('Пропусков в целевой переменной нет.')
    for c in feature_cols:
        if not np.issubdtype(df[c].dtype, np.number):
            try:
                df[c] = pd.to_numeric(df[c].astype(str).str.replace(',', '.', regex=False).str.replace(' ', '', regex=False), errors='raise')
            except Exception:
                pass
    numeric_cols = df[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in feature_cols if c not in numeric_cols]
    for c in numeric_cols:
        _med = df[c].median()
        df[c] = df[c].fillna(_med)
    for c in categorical_cols:
        if df[c].isna().any():
            _mode = df[c].mode(dropna=True)
            _mode = _mode.iloc[0] if not _mode.empty else 'missing'
            df[c] = df[c].fillna(_mode)
    _iqr_k = 1.5
    _mask_keep = pd.Series(True, index=df.index)
    for c in numeric_cols:
        _q1 = df[c].quantile(0.25)
        _q3 = df[c].quantile(0.75)
        _iqr = _q3 - _q1
        if _iqr == 0:
            continue
        _lo = _q1 - _iqr_k * _iqr
        _hi = _q3 + _iqr_k * _iqr
        _ok = df[c].between(_lo, _hi, inclusive='both')
        _mask_keep = _mask_keep & _ok
    _q1y = df[target_col].quantile(0.25)
    _q3y = df[target_col].quantile(0.75)
    _iqry = _q3y - _q1y
    if _iqry != 0:
        _loy = _q1y - _iqr_k * _iqry
        _hiy = _q3y + _iqr_k * _iqry
        _y_ok = df[target_col].between(_loy, _hiy, inclusive='both')
        _mask_keep = _mask_keep & _y_ok
    _n_before = int(len(df))
    df = df.loc[_mask_keep].reset_index(drop=True)
    _n_after = int(len(df))
    print(f'Удалено строк с выбросами: {_n_before - _n_after} из {_n_before}')
    handled_by_quantile = set()
    for c in numeric_cols:
        _vals = df[c].values.astype(float)
        if len(_vals) < 2:
            continue
        _counts, _ = np.histogram(_vals, bins='auto')
        _peaks, _ = find_peaks(_counts)
        if len(_peaks) >= 2:
            _qt = QuantileTransformer(output_distribution='normal', n_quantiles=min(100, len(_vals)))
            df[c] = _qt.fit_transform(_vals.reshape(-1, 1)).ravel()
            handled_by_quantile.add(c)
    boxcox_lambdas = {}
    boxcox_shifts = {}
    for c in numeric_cols:
        if c in handled_by_quantile:
            continue
        _skew = pd.Series(df[c]).skew()
        if abs(_skew) < 0.5:
            continue
        _minv = df[c].min()
        _shift = 0.0
        if _minv <= 0:
            _shift = -_minv + 1e-06
            df[c] = df[c] + _shift
            boxcox_shifts[c] = _shift
        if df[c].nunique() > 1:
            _tr, _lam = boxcox(df[c].values)
            df[c] = _tr
            boxcox_lambdas[c] = _lam
    X_encoded = pd.get_dummies(df[feature_cols], columns=categorical_cols, drop_first=True)
    remove_high_corr = False
    if remove_high_corr:
        _corr = X_encoded.corr().abs()
        _upper = _corr.where(np.triu(np.ones(_corr.shape), k=1).astype(bool))
        _to_drop = set()
        for col in _upper.columns:
            if any(_upper[col] > 0.95):
                _to_drop.add(col)
        if _to_drop:
            X_encoded = X_encoded.drop(columns=list(_to_drop))
            print('Удалены высоко коррелирующие признаки:', list(_to_drop))
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_encoded.values)
    X_final = pd.DataFrame(X_scaled, columns=X_encoded.columns)
    y_final = df[target_col].copy()
    print('Форма X_final:', X_final.shape)
    print('Форма y_final:', y_final.shape)
    return X_final, y_final
