"""Streamlit: те же данные и вычисления, что у REST API."""
import altair as alt
import pandas as pd
import streamlit as st

from src.service.system import snapshot
from src.service.api import LABELS, value


# Русские подписи используются только при отображении данных.
HISTORY_LABELS = {
    'high_share': 'Доля высокого риска',
    'actual': 'Фактическая доля отмен',
    'mean_probability': 'Средняя вероятность отмены',
    'at_risk': 'Стоимость под риском',
    'expected': 'Ожидаемое число отмен',
    'count': 'Количество бронирований',
    'adr': 'Средняя стоимость ночи',
}
PSI_LABELS = {
    'adr': 'Стоимость ночи',
    'country': 'Страна гостя',
    'deposit_type': 'Тип депозита',
    'lead_time': 'Срок до заезда',
    'market_segment': 'Сегмент рынка',
}
METRIC_LABELS = {
    'roc_auc': 'ROC-AUC', 'pr_auc': 'PR-AUC', 'brier': 'Оценка Брайера',
    'precision': 'Точность', 'recall': 'Полнота', 'f1': 'F1',
    'accuracy': 'Доля верных ответов', 'tn': 'TN', 'fp': 'FP',
    'fn': 'FN', 'tp': 'TP', 'cost': 'Стоимость ошибок (усл. ед.)',
    'n': 'Количество записей', 'actual': 'Фактическая доля отмен',
    'predicted': 'Средняя вероятность отмены',
}
TABLE_LABELS = {
    'batch': 'Порция', 'row_id': 'Номер записи', 'hotel': 'Отель',
    'arrival': 'Дата заезда', 'expected': 'Ожидаемые отмены, ед.',
    'probability': 'Вероятность отмены', 'risk': 'Риск',
    'adr': 'Стоимость ночи, €', 'nights': 'Число ночей',
}


def history_chart(frame, labels, y_title, number_format=',.0f', fraction=False):
    """График по порциям: русские подписи, нулевая ось и подсказки."""
    plot = frame.rename(columns=labels).rename_axis('Порция').reset_index()
    series = [column for column in plot.columns if column != 'Порция']
    long = plot.melt(id_vars='Порция', var_name='Показатель', value_name='Значение')
    scale = alt.Scale(domain=[0, 1]) if fraction else alt.Scale(zero=True)
    legend = alt.Legend(title=None, orient='bottom', columns=1, labelLimit=350, labelFontSize=12, offset=12)
    return (
        alt.Chart(long)
        .mark_line(point=True, strokeWidth=2)
        .encode(
            x=alt.X('Порция:N', sort=plot['Порция'].tolist(),
                    axis=alt.Axis(title='Порция данных', labelAngle=0)),
            y=alt.Y('Значение:Q', scale=scale,
                    axis=alt.Axis(title=y_title, format=number_format)),
            color=alt.Color('Показатель:N', sort=series,
                            legend=legend if len(series) > 1 else None),
            tooltip=[
                alt.Tooltip('Порция:N'),
                alt.Tooltip('Показатель:N'),
                alt.Tooltip('Значение:Q', format='.1%' if fraction else ',.2f'),
            ],
        )
        .properties(height=260, autosize=alt.AutoSizeParams(type="fit-x", contains="padding"))
    )


st.set_page_config(page_title='Риск отмены', layout='wide')
st.title('Риск отмены гостиничных бронирований')
st.warning('Ретроспективная демонстрация. Не для оперативных решений.')
hotel = st.selectbox('Отель', ['Все отели', 'City Hotel', 'Resort Hotel'])
if st.button('Обновить'):
    st.rerun()

s = snapshot(None if hotel == 'Все отели' else hotel)
hist = s['history']
if not hist:
    st.info('Нет обработанных порций')
    st.stop()

last = hist[-1]
st.caption(f"{last['batch']} · прогноз: {last['version']} · активная версия: {s['active']}")
cols = st.columns(3)
for i, (k, label) in enumerate(LABELS.items()):
    v = last[k]
    prev = hist[-2][k] if len(hist) > 1 else None
    cols[i % 3].metric(label, value(k, v), None if v is None or prev is None else value(k, v - prev))

h = pd.DataFrame(hist).set_index('batch')
st.subheader('Динамика ключевых показателей')
c1, c2 = st.columns(2)
with c1:
    st.markdown('**Динамика долей и вероятностей отмены**')
    st.altair_chart(history_chart(h[['high_share', 'actual', 'mean_probability']], HISTORY_LABELS,
                                  'Доля, %', '.0%', fraction=True), use_container_width=True, theme=None)
with c2:
    st.markdown('**Стоимость бронирований под риском**')
    st.altair_chart(history_chart(h[['at_risk']], HISTORY_LABELS, 'Стоимость, €'), use_container_width=True, theme=None)

c3, c4 = st.columns(2)
with c3:
    st.markdown('**Количество бронирований и ожидаемых отмен**')
    st.altair_chart(history_chart(h[['expected', 'count']], HISTORY_LABELS, 'Количество, ед.'),
                    use_container_width=True, theme=None)
with c4:
    st.markdown('**Средняя стоимость ночи**')
    st.altair_chart(history_chart(h[['adr']], HISTORY_LABELS, 'Стоимость ночи, €', ',.1f'),
                    use_container_width=True, theme=None)

st.subheader('Качество всей порции (без фильтра по отелю)')
st.write('Сигналы:', ', '.join(last['flags']))
st.write('Исключено:', last['quality']['excluded'])
metrics = pd.DataFrame([r['metrics'] for r in hist], index=h.index)
st.dataframe(metrics.rename(columns=METRIC_LABELS).rename_axis('Порция'))

st.markdown('**Динамика дрейфа ключевых признаков (PSI)**')
psi = pd.DataFrame([r['quality']['psi'] for r in hist], index=h.index)
st.altair_chart(history_chart(psi, PSI_LABELS, 'Индекс PSI', '.2f'), use_container_width=True, theme=None)
st.markdown('**Результаты проверок качества данных**')
st.json(last['quality']['checks'])

st.subheader('Ожидаемые отмены по датам заезда')
st.dataframe(s['daily'].rename(columns=TABLE_LABELS))
st.subheader('Бронирования высокого риска')
high = s['latest'].loc[s['latest'].risk == 'Высокий'].sort_values('probability', ascending=False).drop(columns=['actual'])
st.dataframe(high.rename(columns=TABLE_LABELS))
# CSV сохраняет исходную схему, чтобы не нарушить совместимость с проектом.
st.download_button('Выгрузить CSV', high.to_csv(index=False), 'high-risk.csv', 'text/csv')
