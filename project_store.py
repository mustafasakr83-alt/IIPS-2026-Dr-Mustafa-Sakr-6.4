"""Portable, session-isolated model and scenario snapshots."""
import base64, io, json, math, tempfile, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import openpyxl
from engine import load_model, DEFAULT_BOOK
from model2 import validate, defaults, matrices
from policy_packages_v4 import validate_row, INSTRUMENTS, legacy_credit_row
from scenario import FIELDS, valid_weights

MAX_BOOK=10*1024*1024
MAX_PROJECT=16*1024*1024
CODES=[f'S{i:02d}' for i in range(1,16)]
INDUSTRIES=CODES[3:11]
NOTICE='البيانات المستخدمة في هذه المنصة عبارة عن قيم تقديرية لأغراض التدريب والمحاكاة، وتحتاج إلى تحديث قبل استخدامها فعلياً في صياغة السياسة الصناعية العراقية.'
KEYS=('targets','weights','diagnoses','shock','base_year','target_year','sector_config','govcap','policy_rows','policy_assumptions','policy_evidence','page_values')

def number(v,lo=0,hi=float('inf')):
    if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or not lo<=v<=hi: raise ValueError('قيمة رقمية غير صالحة')
    return v

def checked_model(raw):
    if not raw or len(raw)>MAX_BOOK: raise ValueError('حجم ملف البيانات غير صالح (الحد 10 ميغابايت)')
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        if sum(x.file_size for x in z.infolist())>100*1024*1024: raise ValueError('حجم البيانات بعد فك الضغط كبير جداً')
    wb=openpyxl.load_workbook(io.BytesIO(raw),data_only=True,read_only=False)
    try:
        specs={'مصفوفة_A_للنموذج':range(2,17),'مزيج_الاستثمار':range(2,17),'معاملات_ومضاعفات':[4,7,9,11,13],'الخط_الأساسي':[3],'افتراضات_استرشادية':range(4,11)}
        for sheet,cols in specs.items():
            ws=wb[sheet]
            for r in range(4,19):
                for col in cols:
                    try: number(ws.cell(r,col).value)
                    except ValueError: raise ValueError(f'قيمة مفقودة أو غير رقمية أو سالبة: {sheet}!{ws.cell(r,col).coordinate}') from None
        for sheet in ('معاملات_ومضاعفات','الخط_الأساسي','افتراضات_استرشادية','مصفوفة_A_للنموذج','مزيج_الاستثمار'):
            if [str(wb[sheet].cell(r,1).value).split(" | ")[0] for r in range(4,19)]!=CODES: raise ValueError(f'ترتيب رموز القطاعات غير صالح في {sheet}')
        for sheet in ('مصفوفة_A_للنموذج','مزيج_الاستثمار'):
            if [str(wb[sheet].cell(3,c).value).split(" | ")[0] for c in range(2,17)]!=CODES: raise ValueError(f'ترتيب أعمدة القطاعات غير صالح في {sheet}')
        for r in range(4,19):
            ws=wb['افتراضات_استرشادية']; number(ws.cell(r,10).value,0,1)
            if not 0<ws.cell(r,7).value<1: raise ValueError('معدل استغلال الطاقة يجب أن يكون أكبر من صفر وأقل من واحد')
    finally: wb.close()
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/'database.xlsx'; p.write_bytes(raw); m=load_model(p)
    matrices(m,defaults(m)); return m

def dump_project(state,raw):
    data={k:state[k] for k in KEYS}; data['sector_config']=data['sector_config'].to_dict('records')
    return json.dumps({'version':'IIPS-project-1','workbook':base64.b64encode(raw).decode('ascii'),'state':data},ensure_ascii=False,allow_nan=False).encode('utf-8')

def restore_project(blob):
    if len(blob)>MAX_PROJECT: raise ValueError('ملف المشروع كبير جداً')
    p=json.loads(blob); s=p['state']
    if p['version']!='IIPS-project-1' or set(s)!=set(KEYS): raise ValueError('صيغة المشروع غير مدعومة')
    raw=base64.b64decode(p['workbook'],validate=True); m=checked_model(raw)
    for k in ('targets','weights'):
        if len(s[k])!=5: raise ValueError('عدد المؤشرات غير صالح')
        for v in s[k]: number(v,0,100 if k=='weights' else float('inf'))
    if not valid_weights(s['weights']): raise ValueError('مجموع الأوزان يجب أن يساوي 100%')
    number(s['shock'],1); number(s['base_year'],2000,2040); number(s['target_year'],s['base_year']+1,2060)
    if not all(isinstance(s[k],int) for k in ('base_year','target_year')): raise ValueError('السنوات غير صالحة')
    if s['govcap'] is not None: number(s['govcap'])
    c=pd.DataFrame(s['sector_config']); expected=['code',*FIELDS]
    if list(c.columns)!=expected: raise ValueError('أعمدة إعدادات القطاعات غير صالحة')
    validate(m,c); s['sector_config']=c
    s['policy_rows']=[r for r in s['policy_rows'] if not legacy_credit_row(r)]
    seen=set()
    for row in s['policy_rows']:
        validate_row(row); key=(row['sector'],row['instrument'])
        if row['sector'] not in INDUSTRIES or row['instrument'] not in INSTRUMENTS.get(row['constraint'],[]) or key in seen: raise ValueError('إجراء سياسة غير صالح أو مكرر')
        seen.add(key)
    for k,allowed in [('diagnoses',INSTRUMENTS),('policy_assumptions',FIELDS)]:
        for code,items in s[k].items():
            if code not in INDUSTRIES or not set(items)<=set(allowed): raise ValueError('بيانات قطاعية غير صالحة')
            for v in items.values(): number(v,0,100)
    for code,value in s['policy_evidence'].items():
        if code not in INDUSTRIES or not isinstance(value,str): raise ValueError('مبررات غير صالحة')
    if not isinstance(s['page_values'],dict): raise ValueError('إعدادات الصفحات غير صالحة')
    def valid_control(v):
        return isinstance(v,str) or (isinstance(v,(int,float)) and math.isfinite(v)) or (isinstance(v,list) and all(isinstance(x,(str,int,float)) and (isinstance(x,str) or math.isfinite(x)) for x in v))
    if not all(isinstance(k,str) and valid_control(v) for k,v in s['page_values'].items()): raise ValueError('قيم عناصر الواجهة غير صالحة')
    s['page_values']={k:v for k,v in s['page_values'].items() if 'ضمان' not in k}
    return raw,m,s
