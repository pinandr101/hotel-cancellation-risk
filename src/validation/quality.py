"""Проверки DQ-01—DQ-11; входная проверка не зависит от меток."""
import numpy as np
import pandas as pd
from src.features.features import arrival_dates, clean_data

CATEGORIES = ['meal', 'market_segment', 'distribution_channel', 'deposit_type', 'customer_type']
KEYS = ['lead_time', 'adr', 'deposit_type', 'market_segment', 'country']


def psi(reference, current, numeric=False):
    if numeric:
        edges = np.unique(np.quantile(reference.dropna(), np.linspace(0, 1, 11)))
        edges = np.r_[-np.inf, edges[1:-1], np.inf]
        reference = pd.cut(reference, edges, include_lowest=True)
        current = pd.cut(current, edges, include_lowest=True)
    a = reference.astype('string').fillna('__MISSING__').value_counts(normalize=True)
    b = current.astype('string').fillna('__MISSING__').value_counts(normalize=True)
    a, b = a.align(b, join='outer', fill_value=0)
    a, b = a.clip(lower=1e-6), b.clip(lower=1e-6)
    a, b = a/a.sum(), b/b.sum()
    return float(((b-a)*np.log(b/a)).sum())


def check_quality(df, schema, reference, start, end, previous_periods=()):
    """Возвращает (очищенные строки, протокол); end — исключительная граница.

    Метка допускается отсутствующей; проверяется отдельно после прогноза.
    Справочники schema — исходная часть; PSI reference — обучение.
    """
    checks = {}
    def add(key, n, severity):
        checks[key] = {'violations': int(n), 'severity': severity}
    expected = [c for c in schema if c != 'is_canceled']
    actual = [c for c in df if c != 'is_canceled']
    # CSV не имеет встроенных типов: проверяем совместимость значений.
    bad_type = sum(int((df[c].notna() & pd.to_numeric(df[c], errors='coerce').isna()).any())
                   for c in expected if c in df and pd.api.types.is_numeric_dtype(schema[c]))
    # Проверка позиции метки, если она имеется.
    add('DQ-01', int(actual != expected or ('is_canceled' in df and list(df) != list(schema))) + bad_type, 'block')
    if checks['DQ-01']['violations']:
        return df.iloc[:0].copy(), {'ok': False, 'checks': checks, 'rows': len(df), 'excluded': len(df)}
    dates = arrival_dates(df)
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    overlap = any(start < pd.Timestamp(b) and end > pd.Timestamp(a) for a,b in previous_periods)
    add('DQ-02', int((dates.isna() | (dates < start) | (dates >= end)).sum()) + int(overlap or start >= end or df.empty), 'block')
    if checks['DQ-02']['violations']:
        return df.iloc[:0].copy(), {'ok': False, 'checks': checks, 'rows': len(df), 'excluded': len(df)}
    out = df.copy()
    for c in expected:
        if pd.api.types.is_numeric_dtype(schema[c]):
            out[c] = pd.to_numeric(out[c], errors='coerce')
    guests = out[['adults','children','babies']].copy()
    guests['children'] = guests.children.fillna(0)
    invalid = {
        'DQ-03': ~out.hotel.isin(['City Hotel','Resort Hotel']),
        'DQ-04': ~(guests.ge(0).all(axis=1) & guests.mod(1).eq(0).all(axis=1) & guests.sum(axis=1).ge(1) & guests.children.le(5) & guests.babies.le(5)),
        'DQ-05': ~out.lead_time.between(0,800),
        'DQ-06': ~out.adr.between(0,1000),
        'DQ-07': ~(out.stays_in_weekend_nights + out.stays_in_week_nights).between(0,60),
    }
    for k, mask in invalid.items(): add(k, mask.sum(), 'exclude')
    unknown = pd.Series(False,index=out.index)
    for c in CATEGORIES:
        mask = ~out[c].isin(schema[c].dropna().unique())
        unknown |= mask
        out[c] = out[c].astype('object').where(~mask, 'Other')
    add('DQ-08', unknown.sum(), 'warn')
    missing = {c: float(df[c].isna().mean()) for c in ['children','country']}
    add('DQ-09', sum(v > .02 for v in missing.values()), 'warn')
    dup = float(df.duplicated().mean())
    add('DQ-10', dup > .40, 'warn')
    keep = ~pd.DataFrame(invalid).any(axis=1)
    out, _ = clean_data(out.loc[keep], require_target=False)
    drift = {c: psi(reference[c], out[c], c in ['lead_time','adr']) for c in KEYS} if len(out) else {}
    add('DQ-11', sum(v > .20 for v in drift.values()), 'warn')
    return out, {'ok': bool(len(out)), 'checks': checks, 'rows': len(df), 'excluded': len(df)-len(out), 'missing': missing, 'duplicate_share': dup, 'psi': drift}


def label_mask(df):
    """Метка не влияет на прогноз; возвращается маска допустимых меток."""
    if 'is_canceled' not in df:
        return pd.Series(False,index=df.index)
    return pd.to_numeric(df.is_canceled, errors='coerce').isin([0,1])
