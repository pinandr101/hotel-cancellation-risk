"""REST API и браузерная панель без дополнительных зависимостей."""
from datetime import date
from typing import Annotated, Literal
import calendar
import html
import io
import time

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel, ConfigDict, Field, model_validator
from src.features.features import REQUIRED, clean_data
from src.service.system import active, connect, load_model, risk, snapshot, LOW, HIGH

app = FastAPI(title='Hotel cancellation risk', version='1.0')
Nonnegative = Annotated[int, Field(ge=0)]
Hotel = Literal['City Hotel','Resort Hotel']

class Booking(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True, allow_inf_nan=False)
    hotel: Hotel
    lead_time: Annotated[int, Field(ge=0,le=800)]
    arrival_date_year: Annotated[int, Field(ge=1900,le=2100)]
    arrival_date_month: Literal['January','February','March','April','May','June','July','August','September','October','November','December']
    arrival_date_day_of_month: Annotated[int, Field(ge=1,le=31)]
    stays_in_weekend_nights: Nonnegative
    stays_in_week_nights: Nonnegative
    adults: Nonnegative
    children: Annotated[int, Field(ge=0,le=5)] | None
    babies: Annotated[int, Field(ge=0,le=5)]
    meal: Literal['BB','HB','FB','SC','Undefined','Other']
    country: Annotated[str, Field(pattern=r'^[A-Z]{3}$')] | None
    market_segment: Literal['Direct','Corporate','Online TA','Offline TA/TO','Complementary','Groups','Aviation','Undefined','Other']
    distribution_channel: Literal['Direct','Corporate','TA/TO','GDS','Undefined','Other']
    is_repeated_guest: Literal[0,1]
    previous_cancellations: Nonnegative
    previous_bookings_not_canceled: Nonnegative
    reserved_room_type: Annotated[str,Field(pattern=r'^[A-Z]$')]
    deposit_type: Literal['No Deposit','Non Refund','Refundable']
    agent: Nonnegative | None
    company: Nonnegative | None
    customer_type: Literal['Transient','Transient-Party','Contract','Group','Other']
    adr: Annotated[float, Field(ge=0,le=1000)]
    required_car_parking_spaces: Nonnegative
    total_of_special_requests: Nonnegative

    @model_validator(mode='after')
    def valid_booking(self):
        date(self.arrival_date_year,list(calendar.month_name).index(self.arrival_date_month),self.arrival_date_day_of_month)
        if self.adults+(self.children or 0)+self.babies < 1:
            raise ValueError('Необходимо указать хотя бы одного гостя')
        if self.stays_in_weekend_nights+self.stays_in_week_nights>60:
            raise ValueError('Не более 60 ночей')
        return self

@app.get('/health')
def health():
    try:
        with connect() as db:
            v=active(db); load_model(db,v)
        return {'status':'ok','version':v,'mode':'retrospective_demo'}
    except Exception as exc:
        raise HTTPException(503,'Model unavailable') from exc

@app.post('/predict')
def predict(booking: Booking):
    data,_=clean_data(pd.DataFrame([booking.model_dump()],columns=REQUIRED))
    if len(data)!=1: raise HTTPException(422,'Invalid booking')
    with connect() as db:
        v=active(db); model=load_model(db,v)
    p=float(model.predict_proba(data)[0,1]); return {'probability':p,'risk':str(risk(p).item()),'version':v,'mode':'retrospective_demo','tau1':LOW,'tau2':HIGH}

@app.get('/kpi')
def kpi(hotel: Hotel | None = None):
    s=snapshot(hotel); return {'active':s['active'],'scope':hotel or 'all','history':s['history'],'daily':s['daily'].to_dict(orient='records')}

@app.get('/high-risk.csv')
def export(hotel: Hotel | None = None):
    latest=snapshot(hotel)['latest']; high=latest.loc[latest.risk=='Высокий'].drop(columns=['actual'])
    return Response(high.to_csv(index=False), media_type='text/csv', headers={'Content-Disposition':'attachment; filename=high-risk.csv'})

LABELS = {'high_share':'Высокий риск, %','at_risk':'Стоимость под риском, €','expected':'Ожидаемые отмены, ед.','actual':'Фактические отмены, %','count':'Бронирования, ед.','adr':'Средняя цена ночи, €'}

def value(key,v):
    if v is None:return '—'
    if key in ['high_share','actual']: return f'{100*v:.1f}'
    if key=='count':return f'{v:,}'.replace(',',' ')
    return f'{v:,.1f}'.replace(',',' ')


def chart(history, keys, caption):
    # SVG создаётся из фактической истории; масштабы независимы для разных единиц.
    colors=['#26749a','#b56b2c','#676aa4']; w,h=510,165; left=55; right=490; top=23; bottom=125
    vals=[r.get(k) for r in history for k in keys if r.get(k) is not None]; lo=0; hi=max(vals+[.001])*1.1
    pts=lambda i,v: (left+(right-left)*i/max(len(history)-1,1),bottom-(bottom-top)*v/hi)
    svg=f'<svg viewBox="0 0 {w} {h}" role="img"><text x="8" y="14" font-size="12" font-weight="bold">{html.escape(caption)}</text>'
    for i in range(3):
        y=top+(bottom-top)*i/2; svg+=f'<path d="M{left},{y} H{right}" stroke="#d5dce2"/><text x="5" y="{y+4}" font-size="10">{hi*(1-i/2):.2g}</text>'
    for j,k in enumerate(keys):
        xy=[pts(i,r[k]) for i,r in enumerate(history) if r.get(k) is not None]; c=colors[j]
        svg+=f'<polyline points="'+ ' '.join(f'{x},{y}' for x,y in xy)+f'" fill="none" stroke="{c}" stroke-width="2"/>'
        for x,y in xy: svg+=f'<circle cx="{x}" cy="{y}" r="3" fill="{c}"/>'
        svg+=f'<text x="{60+j*145}" y="156" font-size="10" fill="{c}">{html.escape(k)}</text>'
    for i,r in enumerate(history):
        x,_=pts(i,0);svg+=f'<text x="{x}" y="140" text-anchor="middle" font-size="10">{html.escape(r["batch"][-2:])}</text>'
    return svg+'</svg>'

@app.get('/',response_class=HTMLResponse)
def dashboard(hotel: Hotel | None = None):
    s=snapshot(hotel); hist=s['history']; last=hist[-1] if hist else None
    body='<h1>Риск отмены гостиничных бронирований</h1><p class="muted">Ретроспективная демонстрация — не для оперативных решений</p>'
    body+='<nav><a href="/">Все отели</a> · <a href="/?hotel=City%20Hotel">City Hotel</a> · <a href="/?hotel=Resort%20Hotel">Resort Hotel</a></nav>'
    if last:
        body+=f'<h2>{last["batch"]} · {html.escape(hotel or "Все отели")} · прогноз {html.escape(last["version"])}; активная версия {html.escape(s["active"])}</h2><section class="cards">'
        for key,label in LABELS.items():
            v=last[key]; previous=hist[-2][key] if len(hist)>1 else None; delta='—' if v is None or previous is None else value(key,v-previous)
            body+=f'<article><small>{label}</small><strong>{value(key,v)}</strong><small>Δ к прошлой порции: {delta}</small></article>'
        body+='</section>'
        body+=f'<p class="warn">Сигналы: {html.escape(", ".join(last["flags"]) or "нет")} | Исключено: {last["quality"]["excluded"]} | ROC-AUC: {last["metrics"]["roc_auc"]:.3f}</p>' if last['metrics']['roc_auc'] is not None else '<p>Разметка недоступна: качество модели не рассчитано.</p>'
        body+='<div class="charts">'+chart(hist,['high_share','actual','mean_probability'],'Доли (0–1)')+chart(hist,['at_risk'],'Стоимость под риском, €')+chart(hist,['expected','count'],'Число бронирований / отмен')+chart(hist,['adr'],'Цена ночи, €')+'</div>'
        drift='; '.join(f'{k}: {v:.3f}' for k,v in last['quality']['psi'].items()); body+=f'<p><b>PSI (порог 0,20):</b> {html.escape(drift)}. <b>Метрики и DQ:</b> по всей порции.</p>'
        high=s['latest'].loc[s['latest'].risk=='Высокий'].sort_values('probability',ascending=False).drop(columns=['actual','risk','batch']); body+='<h2>Бронирования высокого риска</h2>'+f'<a href="/high-risk.csv'+('?hotel='+hotel.replace(' ','%20') if hotel else '')+'">Выгрузить CSV</a>'+high.head(8).to_html(index=False,float_format=lambda x:f'{x:.3f}',escape=True)
        body+='<h2>Ожидаемые отмены по датам и отелям</h2>'+s['daily'].head(10).to_html(index=False,float_format=lambda x:f'{x:.2f}',escape=True)
    else:body+='<p>Нет обработанных порций.</p>'
    return '<!DOCTYPE html><html lang="ru"><meta charset="utf-8"><title>Панель гостиничных бронирований</title><style>body{font-family:Arial,sans-serif;background:#f4f6f8;color:#182b3c;margin:24px auto;max-width:1120px;padding:0 20px}h1{font-size:26px;margin:0}h2{font-size:18px}p{font-size:13px}.muted{color:#536679}.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}article{padding:10px 14px;background:white;border:1px solid #d5dce2;border-radius:6px;display:grid;gap:4px}strong{font-size:25px}small{font-size:12px}.charts{display:grid;grid-template-columns:1fr 1fr;gap:10px}svg{background:white;border:1px solid #d5dce2;border-radius:6px;width:100%}.warn{background:#fff2d6;padding:10px}table{border-collapse:collapse;width:100%;font-size:12px;background:white}td,th{border:1px solid #d5dce2;padding:4px;text-align:left}a{color:#175b85}</style>'+body+'</html>'
