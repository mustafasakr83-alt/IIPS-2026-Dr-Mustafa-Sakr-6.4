import io
from html import escape
from pathlib import Path
import json
from policy_packages_v4 import proposals, totals, validate_row, INSTRUMENTS, legacy_credit_row
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
from model2 import load_model, defaults, baseline, compare, run, contributions, SHOCKS, SIGN, matrices
from report_export import pdf_report
from sector_ui import industrial_indices, merge_sector_rows
from scenario import FIELDS, valid_weights, before_after
from integrated import MODES, configurations, resource_table, reverse, funding
from workflow import MENU, SETTINGS, PAGE_LABELS, TIME_NOTE, TIME_SCOPE, SHARED_PAGES, shared_token, legacy_value, comparison_table, binding_constraints, normalize_case_inputs
from resource_defaults import RESOURCE_FIELDS, replace_unconstrained_rows
import logging
from training_cases import CASES, load_case, case_bytes
from project_store import DEFAULT_BOOK, NOTICE, checked_model, dump_project, restore_project
st.set_page_config(page_title='المنصة التدريبية لمحاكاة تصميم السياسات الصناعية | IIPS', layout='wide', page_icon='🏭')
st.markdown('<style>@import url(\'https://fonts.googleapis.com/css2?family=Cairo:wght@400;600;700;800&display=swap\');.stApp{background:#f1f6fa;direction:rtl;font-family:Cairo,sans-serif}[data-testid="stSidebar"]{direction:rtl}[data-testid="stSidebar"]{color:#132d49;background:#e6eef6!important}[data-testid="stSidebar"] [data-testid="stMarkdownContainer"], [data-testid="stSidebar"] label, [data-testid="stSidebar"] label p{color:#132d49!important}[data-testid="stSidebar"] button{background:#fff!important;color:#132d49!important}[data-testid="stSidebar"] button p{color:#132d49!important}[data-testid="stSidebar"] [role="radiogroup"] label div,[data-testid="stSidebar"] [data-baseweb="select"] div{color:#132d49!important}[data-testid="stSidebar"] [data-baseweb="select"]>div{background:#fff!important}[data-testid="stSlider"] [role="slider"]{border:2px solid #087f82!important}[data-testid="stSlider"] [data-testid="stThumbValue"]{color:#132d49!important}.block-container{max-width:1500px;padding-top:1rem}h1,h2,h3{font-family:Cairo,sans-serif!important;text-align:right}[data-testid="stMetric"]{background:white;border:1px solid #d2e2ee;border-radius:12px;padding:12px}.title{background:linear-gradient(110deg,#eaf7f8,#fff);padding:18px;border-radius:14px;border:1px solid #b7d8e0;color:#092e4a;font-size:27px;font-weight:800}.section{background:linear-gradient(90deg,#11657c,#078786);color:white;font-weight:800;padding:7px 14px;border-radius:8px;margin:14px 0}.alert{background:#ffedcb;color:#633d0b;border-radius:8px;padding:10px;margin:12px 0}</style>', unsafe_allow_html=True)

st.markdown('<style>\n[data-testid="stSidebar"] [data-testid="stBaseButton-primary"]{background:#087f82!important;color:white!important;border:1px solid #087f82!important}\n[data-testid="stSidebar"] [data-testid="stBaseButton-primary"] p{color:white!important}\n[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"]{border:1px solid #d1dce6!important}\n[data-testid="stSidebar"] [data-testid="stExpander"] summary,[data-testid="stSidebar"] [data-testid="stExpander"] summary p{color:#132d49!important}\n.iips-table{overflow-x:auto;border:1px solid #d2e2ee;border-radius:10px;background:#fff;margin:8px 0 14px;direction:rtl}\n.iips-table table{border-collapse:separate;border-spacing:0;width:100%;min-width:680px;direction:rtl;font-size:14px;text-align:center}\n.iips-table th,.iips-table td{padding:12px 13px;border-bottom:1px solid #dfe8ef;border-left:1px solid #e8eef3;white-space:nowrap;color:#132d49}\n.iips-table th{background:#e1edf2;font-weight:700;white-space:normal;min-width:108px}\n.iips-table th:first-child,.iips-table td:first-child{position:sticky;right:0;z-index:2;text-align:right;min-width:138px;background:#f5f8fa;font-weight:700}\n.iips-table thead th:first-child{background:#d5e7ee;z-index:3}\n.iips-table tbody tr.after td{background:#f1f9f8}.iips-table tbody tr.delta td{background:#e5f1f1;font-weight:700;border-top:2px solid #8dc3c4}\n.iips-table tbody tr.after td:first-child{background:#e8f6f3}.iips-table tbody tr.delta td:first-child{background:#d4eae6}\n.iips-table .numeric{direction:ltr;font-variant-numeric:tabular-nums}\n</style>',unsafe_allow_html=True)
px.defaults.color_discrete_map={"قبل السياسة":"#95675c","بعد السياسة":"#087f82"}

@st.cache_resource
def model():
    return load_model()
m = st.session_state.get("active_model")
if m is None:
    m = model()
c = defaults(m)
idx = industrial_indices(m)
codes = [m['codes'][i] for i in idx]
names = [m['names'][i] for i in idx]
base = baseline(m)
goals = ['الإنتاج', 'القيمة المضافة', 'الصادرات', 'الواردات', 'العمالة']
issues = ['الكهرباء والطاقة', 'الغاز والوقود', 'المياه', 'التمويل', 'المهارات', 'التكنولوجيا', 'المواصفات والجودة', 'النفاذ إلى الأسواق', 'المدخلات المستوردة']

def init(key, val):
    if key not in st.session_state:
        st.session_state[key] = val
init('editor_revision', 0)
init('page_values', {})
init('project_revision', 0)
init('sector_config', defaults(m))
init('govcap', None)
init('policy_assumptions', {})
init('policy_evidence', {})
init('demo_loaded', False)
init('policy_rows', [])
init('targets', (base * np.array([1.2, 1.3, 1.5, 0.8, 1.19])).tolist())
init('weights', [20.0, 30.0, 20.0, 15.0, 15.0])
init('diagnoses', {})
init('shock', 1000000.0)
init('base_year', 2024)
init('target_year', 2030)
c = st.session_state.sector_config.copy()

def title(s):
    st.markdown(f'<div class="section">{s}</div>', unsafe_allow_html=True)

def gap():
    return (np.array(st.session_state.targets) - base) * SIGN

def effects(amount=None, fx=0, config=None):
    return compare(m, c if config is None else config, float(st.session_state.page_values.get('global|case_amount',st.session_state.shock) if amount is None else amount), SHOCKS[0], float(fx), st.session_state.govcap)[idx]

def ranking(amount=None, fx=0, config=None):
    e = effects(amount, fx, config)
    g = gap()
    z = contributions(e, g)
    z[:, g <= 0] = np.nan
    w = np.array(st.session_state.weights) / 100
    score = np.nansum(z * w, axis=1)
    if not valid_weights(st.session_state.weights) or any((g <= 0) & (w > 0)):
        score[:] = np.nan
    d = pd.DataFrame({'الرمز': codes, 'الصناعة': names, 'المؤشر المركب': score})
    for j, k in enumerate(goals):
        d['مساهمة ' + k + ' %'] = z[:, j]
    return (d.sort_values('المؤشر المركب', ascending=False, na_position='last').reset_index(drop=True), e, z)

def sector(key):
    return page_input(st, 'selectbox', 'الصناعة', codes, index=codes.index('S07') if 'S07' in codes else 0, format_func=lambda x: names[codes.index(x)], key=key)

def case_context(code,amount,fx):
    v=st.session_state.page_values
    label=v.get('global|training_label','مشروع مخصص')
    cap=st.session_state.govcap
    st.caption(f'المشروع: {label} | الصناعة: {code} — {names[codes.index(code)]} | الاستثمار المطلوب: {amount/1000:,.2f} مليار دينار | السقف الحكومي: '+('غير مفعل' if cap is None else f'{cap/1000:,.2f} مليار دينار')+f' | تغير الصرف: {fx}%')
    if v.get('global|training_sector') and (code!=v['global|training_sector'] or not np.isclose(amount,v.get('global|training_amount',amount))):
        st.warning('المدخلات الحالية تختلف عن الحالة التدريبية المحملة. لا يؤدي تغيير الصناعة وحده إلى تحميل مشروعها. لاستعادة المثال الأصلي اختر الحل المتكامل من الحالات التدريبية الجاهزة.')

def show_comparison(table):
    """RTL result table; only presentation is rounded, export retains raw values."""
    headers=''.join('<th scope="col">'+escape(str(k))+'</th>' for k in table.columns)
    body=[]
    for _,row in table.iterrows():
        scenario=str(row.iloc[0]); cls='delta' if scenario.startswith('الفرق') else 'after' if scenario=='بعد السياسة' else 'before'
        cells=[]
        for j,v in enumerate(row):
            numeric=isinstance(v,(int,float,np.number)) and not isinstance(v,bool)
            text='—' if pd.isna(v) else (f'{float(v):,.0f}' if numeric and 'وظائف' in str(table.columns[j]) else f'{float(v):,.2f}' if numeric else str(v))
            cells.append('<td'+(' class="numeric"' if numeric else '')+'>'+escape(text)+'</td>')
        body.append('<tr class="'+cls+'">'+''.join(cells)+'</tr>')
    st.markdown('<div class="iips-table" dir="rtl"><table><thead><tr>'+headers+'</tr></thead><tbody>'+''.join(body)+'</tbody></table></div>',unsafe_allow_html=True)

def download(d, name):
    st.download_button('⬇ تنزيل CSV', d.to_csv(index=False).encode('utf-8-sig'), name, mime='text/csv', key='csv_' + name, on_click='ignore')
if not st.session_state.demo_loaded:
    st.session_state.policy_rows = [{'sector': 'S07', 'constraint': 'المدخلات المستوردة', 'instrument': 'تنمية الموردين المحليين', 'cost': 20.0, 'kind': 'إنفاق مباشر'}, {'sector': 'S07', 'constraint': 'التكنولوجيا', 'instrument': 'تحديث المعدات وخطوط الإنتاج', 'cost': 80.0, 'kind': 'إنفاق مباشر'}, {'sector': 'S07', 'constraint': 'المواصفات والجودة', 'instrument': 'دعم الاعتماد والمطابقة', 'cost': 15.0, 'kind': 'إنفاق مباشر'}, {'sector': 'S07', 'constraint': 'المهارات', 'instrument': 'تدريب مهني متخصص', 'cost': 10.0, 'kind': 'إنفاق مباشر'}]
    st.session_state.diagnoses['S07'] = {'المدخلات المستوردة': 88, 'التكنولوجيا': 85, 'التمويل': 75, 'المواصفات والجودة': 70, 'المهارات': 65}
    st.session_state.diagnoses['S07'] = {issue: st.session_state.diagnoses['S07'].get(issue, 50) for issue in issues}
    st.session_state.shock = 1000000.0
    st.session_state.demo_loaded = True
# Also clean a session carried over from an earlier running version.
st.session_state.policy_rows = [r for r in st.session_state.policy_rows if not legacy_credit_row(r)]
st.session_state.page_values = {k:v for k,v in st.session_state.page_values.items() if 'ضمان' not in k}

normalize_case_inputs(st.session_state)

def reset_demo():
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    st.rerun()
st.sidebar.title('🏭 IIPS v4.6.4')
st.sidebar.caption('من الإعدادات إلى تقييم السياسة')
menu=MENU
init('workflow_page',MENU[0])
def navigate(page):
    st.session_state.workflow_page=page
p=st.session_state.workflow_page
if p not in menu: p=menu[0]
def nav_button(host,page):
    host.button(PAGE_LABELS[page],key='nav_'+page,on_click=navigate,args=(page,),type='primary' if p==page else 'secondary',width='stretch')
def active_book():
    return st.session_state.get('workbook_bytes', DEFAULT_BOOK.read_bytes())

def clear_widget_state():
    from project_store import KEYS
    keep=set(KEYS)|{'active_model','workbook_bytes','project_revision','editor_revision','demo_loaded'}
    for key in list(st.session_state.keys()):
        if key not in keep:
            del st.session_state[key]
    st.session_state.project_revision += 1
    st.session_state.editor_revision += 1

def training_panel(host, prefix):
    host.caption('الحالات مدمجة في التطبيق؛ لا حاجة إلى تنزيل JSON. تحميل حالة يستبدل المشروع الحالي في الجلسة.')
    label=host.selectbox('اختر الحالة التدريبية',list(CASES),key=prefix+'_case')
    host.download_button('تنزيل ملف المشروع المختار (JSON)',case_bytes(label),CASES[label],mime='application/json',key=prefix+'_download',on_click='ignore')
    confirmed=host.checkbox('حفظت عملي وأوافق على استبدال المشروع الحالي',key=prefix+'_confirm')
    if host.button('تحميل الحالة التدريبية',key=prefix+'_load',disabled=not confirmed) and confirmed:
        try:
            raw,new_model,new_state=load_case(label)
        except Exception as exc:
            host.error(f'تعذر تحميل الحالة: {exc}')
        else:
            normalize_case_inputs(new_state)
            st.session_state.update(new_state)
            st.session_state.active_model=new_model
            st.session_state.workbook_bytes=raw
            clear_widget_state()
            st.session_state.workflow_page='المفاضلة بين القطاعات' if label=='المفاضلة بين الصناعات' else ('تشخيص القطاعات' if 'بداية التمرين' in label else 'أثر حزمة السياسات')
            st.rerun()
nav_button(st.sidebar,menu[0])
with st.sidebar.expander('01 | الإعدادات',expanded=p in SETTINGS):
    for dest in SETTINGS: nav_button(st,dest)
for dest in menu[4:]: nav_button(st.sidebar,dest)

analysis_pages = ['تصميم حزمة السياسات','المحاكاة القطاعية','التخطيط العكسي','المفاضلة بين القطاعات','حساسية سعر الصرف','التمويل','التقارير']
mode_key='global|scenario_mode'
mode=st.session_state.page_values.get(mode_key, MODES[2])
if mode not in MODES: mode=MODES[2]
sidebar_mode_key='scenario_mode_'+str(st.session_state.project_revision)
if p in analysis_pages:
    mode=st.sidebar.selectbox('سيناريو التحليل', MODES, index=MODES.index(mode), key=sidebar_mode_key)
    st.session_state.page_values[mode_key]=mode

def page_input(host, method, label, *args, **kwargs):
    # Keep independent input selections after navigating away from a page.
    local_token = p + '|' + str(kwargs.pop('key', label))
    token = shared_token(p, local_token)
    stored = st.session_state.page_values
    prev = stored.get(token, legacy_value(stored, token, local_token))
    args = list(args)
    if method == 'selectbox':
        opts=list(args[0]); args[0]=opts
        if prev in opts: kwargs['index']=opts.index(prev)
    elif method == 'multiselect':
        if isinstance(prev,list): kwargs['default']=[x for x in prev if x in args[0]]
    elif method in ('number_input','slider'):
        if isinstance(prev,(int,float)) and not isinstance(prev,bool):
            lo=kwargs.get('min_value',args[0] if len(args)>0 else None)
            hi=kwargs.get('max_value',args[1] if len(args)>1 else None)
            if (lo is None or prev>=lo) and (hi is None or prev<=hi):
                original=kwargs.get('value',args[2] if len(args)>2 else prev)
                prev=int(prev) if isinstance(original,int) else float(prev)
                if len(args)>2: args[2]=prev
                else: kwargs['value']=prev
    widget_key='persist_'+str(st.session_state.project_revision)+'_'+local_token
    kwargs['key']=widget_key
    # Callback commits user edits before rerun. Rehydrate from canonical state,
    # not from a surviving widget belonging to another page or project.
    if token.startswith('global|case_'):
        def commit():
            stored[token]=st.session_state[widget_key]
            stored[local_token]=stored[token]
            if token=='global|case_amount': st.session_state.shock=float(stored[token])
        if prev is not None and widget_key in st.session_state and st.session_state[widget_key]!=prev: st.session_state[widget_key]=prev
        kwargs['on_change']=commit
    result=getattr(host,method)(label,*args,**kwargs)
    stored[token]=result
    stored[local_token]=result
    if token=='global|case_amount': st.session_state.shock=float(result)
    return result


def sync_page_mode(key):
    selected=st.session_state[key]
    st.session_state[sidebar_mode_key]=selected
    st.session_state.page_values[mode_key]=selected

# Synchronise the page selector with the sidebar before rendering the page.
# The callback runs before widgets are instantiated on the next rerun.
if p in analysis_pages:
    local_mode_key='page_scenario_'+str(st.session_state.project_revision)+'_'+p
    st.session_state[local_mode_key]=mode
    mode=st.selectbox('سيناريو التحليل داخل الصفحة', MODES, key=local_mode_key, on_change=sync_page_mode, args=(local_mode_key,))
    st.session_state.page_values[mode_key]=mode
configs=configurations(m,c,st.session_state.policy_assumptions,mode)
if p in analysis_pages and mode!=MODES[0]:
    st.sidebar.caption('القطاعات دون افتراضات بعد السياسة تحتفظ بقيم المرجع. يعتمد سيناريو ما بعد السياسة على القيم المستهدفة المحفوظة.')

def constraint_editor(code):
    i=m['codes'].index(code)
    title('قيود الموارد والافتراضات قبل السياسة وبعدها')
    st.caption('الفرق بالنقاط المئوية. أدخل القيم المستهدفة المدعومة بالأدلة؛ لا تتغير القيم المرجعية.')
    if st.button('إعادة افتراضات هذه الصناعة إلى المرجع', key=p+'_reset_'+code):
        st.session_state.policy_assumptions.pop(code,None)
        st.session_state.policy_evidence.pop(code,None)
        for field in FIELDS:
            st.session_state.pop('policy_input_'+str(st.session_state.project_revision)+'_'+code+'_'+field,None)
        st.session_state.pop('policy_evidence_'+str(st.session_state.project_revision)+'_'+code,None)
        st.rerun()
    for field,label in FIELDS.items():
        old=float(c.loc[i,field]); stored=float(st.session_state.policy_assumptions.get(code,{}).get(field,old))
        value=st.number_input(label+' بعد التدخل %',0.,100.,stored,key='policy_input_'+str(st.session_state.project_revision)+'_'+code+'_'+field)
        st.session_state.policy_assumptions.setdefault(code,{})[field]=value
    evidence=st.text_area('مبررات الافتراضات ومصدرها (اختياري)',value=st.session_state.policy_evidence.get(code,''),key='policy_evidence_'+str(st.session_state.project_revision)+'_'+code)
    st.session_state.policy_evidence[code]=evidence
    table=resource_table(c,code,st.session_state.policy_assumptions)
    show_comparison(table)
    download(table,'resource_comparison.csv')
    st.caption('المحتوى المستورد يدخل في حساب حساسية سعر الصرف؛ عند تغير صرف صفر لا يتغير الأثر بسبب هذا المدخل وحده. تُستكمل تقديرات التحسن بأدلة فنية واقتصادية.')
    return [dict(sector=k,field=f,value=v) for k,fs in st.session_state.policy_assumptions.items() for f,v in fs.items()], evidence

st.markdown(f'<div class="title">{PAGE_LABELS[p]}<br><small style="font-size:15px">IIPS v4.6.4 | إعداد: د. مصطفى صقر | مستشار اقتصادي بوكالة الاتحاد الأفريقي للتنمية</small></div>', unsafe_allow_html=True)
if p in analysis_pages:
    st.caption('سيناريو التحليل: '+mode)
    if mode!=MODES[0] and not st.session_state.policy_assumptions:
        st.warning('لم تُحفظ افتراضات ما بعد السياسة؛ ستتطابق النتائج مع المرجع.')
if p in analysis_pages or p=='أثر حزمة السياسات':
    st.caption(TIME_NOTE)
if p=='أثر حزمة السياسات':
    st.caption('بعد توصيف الحزمة، اقرأ أثرها الإضافي ثم انتقل إلى تحليل الاستثمار.')
    cols=st.columns(4)
    for col,label,dest in zip(cols,['الأهداف','التشخيص','قيود المرجع','تصميم الحزمة'],['الأهداف الوطنية','تشخيص القطاعات','إعدادات المحاكاة','تصميم حزمة السياسات']):
        col.button(label,key='quick_'+dest,on_click=navigate,args=(dest,))
    if not st.session_state.policy_assumptions:
        st.info('يمكن استرجاع مشروع تدريبي جاهز من إدارة المشروعات. دون افتراضات مختلفة بعد التدخل، لا يوجد أثر إضافي محسوب.')
if p == 'لوحة القيادة':
    banner=Path(__file__).with_name('iips_training_banner.webp')
    if banner.is_file(): st.image(str(banner),width='stretch')
    st.caption('منصة تدريبية لتصميم وتقييم السياسات الصناعية العراقية')
    cols=st.columns(2)
    for col,label,dest in zip(cols,['بدء إعداد المشروع','الحالات التدريبية وإدارة المشروعات'],['الأهداف الوطنية','إدارة المشروعات']):
        col.button(label,key='home_'+label,on_click=navigate,args=(dest,),width='stretch')
elif p == 'الأهداف الوطنية':
    title('سنة الأساس والمستهدفات القابلة للإدخال')
    a, b = st.columns(2)
    st.caption('السنوات تحدد أفق المستهدفات فقط؛ لا تُشغّل المحرك سنوياً ولا تحول النتائج إلى تراكم زمني. القيم المرجعية مستمدة من قاعدة البيانات النشطة.')
    st.session_state.base_year = a.number_input('سنة الأساس', 2000, 2040, int(st.session_state.base_year))
    st.session_state.target_year = b.number_input('سنة الهدف', int(st.session_state.base_year) + 1, 2060, max(int(st.session_state.target_year), int(st.session_state.base_year) + 1))
    vals = []
    for j, k in enumerate(goals):
        a, b, c3 = st.columns(3)
        a.write(f'**{k}** | الأساس: {base[j]:,.2f}')
        v = b.number_input('المستهدف: ' + k, min_value=0.0, value=float(st.session_state.targets[j]), key='t' + str(j), format='%.3f')
        c3.metric('نسبة التغير', f'{(v / base[j] - 1) * 100:+.1f}%' if base[j] else 'غير منطبق')
        vals.append(v)
    st.session_state.targets = vals
    d = pd.DataFrame({'المؤشر': goals, 'سنة الأساس': st.session_state.base_year, 'قيمة الأساس': base, 'السنة المستهدفة': st.session_state.target_year, 'القيمة المستهدفة': vals, 'نسبة التغير %': (np.divide(np.array(vals), base, out=np.full_like(base, np.nan, dtype=float), where=base != 0) - 1) * 100, 'فجوة الهدف': gap()})
    st.dataframe(d, hide_index=True, width='stretch')
    download(d, 'targets.csv')
    with st.expander('لوحة المؤشرات الوطنية والقطاعية',expanded=False):
        title('المؤشرات الوطنية وقيم الأساس')
        for j, col in enumerate(st.columns(5)):
            factor=1000 if j<4 else 1
            unit='مليار دينار' if j<4 else 'وظيفة'
            col.metric(goals[j]+' ('+unit+')', f'{base[j]/factor:,.1f}', f'المستهدف {st.session_state.targets[j]/factor:,.1f}', delta_color='off')
        title('القيم القطاعية')
        d = pd.DataFrame({'الصناعة': names, 'الإنتاج': [m['baseline'][i] for i in idx], 'القيمة المضافة': [m['baseline'][i] * m['va'][i] for i in idx], 'الصادرات': [m['baseline'][i] * m['export'][i] for i in idx], 'الواردات': [m['baseline'][i] * m['imports'][i] for i in idx], 'العمالة': [m['baseline'][i] * m['jobs'][i] / 1000 for i in idx]})
        st.dataframe(d, hide_index=True, width='stretch')
elif p == 'تشخيص القطاعات':
    code = sector('diagnosis')
    old = st.session_state.diagnoses.get(code, {x: 50 for x in issues})
    title('تقييم شدة المشكلات (0–100)')
    st.caption('حرّك المؤشر أو أدخل الدرجة مباشرة في الحقل الرقمي. تظهر القيمة الحالية دائماً من 0 إلى 100.')
    scores = {}
    def sync_diagnosis(source, destination):
        st.session_state[destination]=int(st.session_state[source])
    for issue in issues:
        a,b=st.columns([3,1])
        prefix='diagnosis_'+str(st.session_state.project_revision)+'_'+code+'_'+issue
        sk,nk=prefix+'_slider',prefix+'_number'
        init(sk,int(old.get(issue,50)))
        init(nk,int(old.get(issue,50)))
        a.slider(issue,0,100,key=sk,on_change=sync_diagnosis,args=(sk,nk))
        scores[issue]=int(b.number_input('درجة '+issue,0,100,step=1,key=nk,on_change=sync_diagnosis,args=(nk,sk)))
    st.session_state.diagnoses[code] = scores

    def cat(x):
        return 'حرجة' if x > 80 else 'مرتفعة' if x > 60 else 'متوسطة' if x > 40 else 'منخفضة' if x > 20 else 'منخفضة جداً'
    d = pd.DataFrame({'المشكلة': issues, 'درجة الحدة': [scores[x] for x in issues]})
    d['التصنيف'] = d['درجة الحدة'].map(cat)
    d = d.sort_values('درجة الحدة', ascending=False)
    title('ملخص المشكلات حسب الحدة')
    st.dataframe(d, hide_index=True, width='stretch')
    groups = {k: pd.Series([f"{row['المشكلة']} ({row['درجة الحدة']})" for _, row in d.iterrows() if row['التصنيف'] == k]) for k in ['حرجة', 'مرتفعة', 'متوسطة', 'منخفضة', 'منخفضة جداً']}
    st.dataframe(pd.DataFrame(groups).fillna(''), hide_index=True, width='stretch')
    download(d, 'diagnosis.csv')
    with st.expander('خريطة الاختناقات القطاعية',expanded=False):
        title('خريطة الاختناقات القطاعية: درجات أولية قابلة للتعديل')
        z = np.array([[st.session_state.diagnoses.get(code, {}).get(x, 50) for x in issues] for code in codes])
        f = px.imshow(z, x=issues, y=names, color_continuous_scale=['#a6e4d9', '#f5d37b', '#e98d8d'], zmin=0, zmax=100, aspect='auto')
        f.update_layout(height=410)
        st.plotly_chart(f, width='stretch')
elif p == 'إعدادات المحاكاة':
    title('قيود الموارد والتمويل ونوع المشروع لكل صناعة')
    st.caption('نسب التوافر الافتراضية تقديرية لأغراض التدريب، وليست قياسات فعلية. تعبر عن نسبة تغطية احتياجات الموارد للتوسع الإنتاجي. حصة إعادة التأهيل تساوي 100 ناقص حصة المشروعات الجديدة.')
    st.info('تستخدم القطاعات الخمسة عشر قيوداً متباينة. قد يظهر قيد في قطاع مورّد يؤثر على الصناعة المختارة عبر الروابط الإنتاجية.')
    if st.button('تحديث صفوف الموارد القديمة ذات القيم الأربع 100% فقط', key='migrate_resources'):
        st.session_state.sector_config = replace_unconstrained_rows(c)
        st.session_state.editor_revision += 1
        st.rerun()
    st.caption('هذا الخيار لا يغير الصفوف المعدلة سابقاً ولا افتراضات ما بعد السياسة أو نسب التمويل؛ احفظ المشروع قبل استخدامه.')
    with st.form('sector_settings'):
        edited = st.data_editor(c.iloc[idx][['code'] + list(FIELDS)].reset_index(drop=True), disabled=['code'], hide_index=True, column_config={'code': st.column_config.TextColumn('رمز الصناعة'), **{k: st.column_config.NumberColumn(v, min_value=0.0, max_value=100.0, step=1.0, required=True) for k, v in FIELDS.items()}}, key='sector_editor_' + str(st.session_state.editor_revision))
        limit = st.checkbox('تطبيق سقف التمويل الحكومي للاستثمار الأولي', value=st.session_state.govcap is not None, key='gov_limit')
        cap = st.number_input('السقف (مليون دينار)', min_value=0.0, value=float(st.session_state.govcap or 0), key='gov_limit_value')
        if st.form_submit_button('حفظ إعدادات المحاكاة'):
            try:
                st.session_state.sector_config = merge_sector_rows(m, c, edited, list(FIELDS))
                st.session_state.govcap = cap if limit else None
                st.session_state.editor_revision += 1
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))
    st.dataframe(pd.DataFrame({'الرمز': codes, 'الصناعة': names}), hide_index=True)
    title('قيود القطاعات السبعة المساندة')
    supporting = c.loc[~c.code.isin(codes), ['code', *RESOURCE_FIELDS]].copy()
    supporting.insert(1, 'القطاع', [m['names'][m['codes'].index(k)] for k in supporting.code])
    supporting = supporting.rename(columns={'code':'الرمز', **{k:FIELDS[k] for k in RESOURCE_FIELDS}})
    st.dataframe(supporting, hide_index=True, width='stretch')
    download(c[['code', *RESOURCE_FIELDS]].rename(columns={'code':'الرمز', **{k:FIELDS[k] for k in RESOURCE_FIELDS}}), 'all_resource_constraints.csv')
    st.caption('اضغط حفظ إعدادات المحاكاة داخل النموذج أولاً، ثم نزّل المشروع لحفظ التغييرات بصورة دائمة.')
    st.caption('هذه إعدادات المرجع؛ اختر السيناريو من القائمة الجانبية لتطبيق افتراضات ما بعد السياسة. السقف هنا يخص الاستثمار الأولي فقط.')
elif p == 'أثر حزمة السياسات':
    code = sector('impact_sector')
    rows = [r for r in st.session_state.policy_rows if r['sector'] in ({code} | set(st.session_state.policy_assumptions))]
    amount = page_input(st, 'number_input', 'الاستثمار المطلوب (مليون دينار)', min_value=1.0, value=float(st.session_state.shock), key='impact_amount')
    fx = page_input(st, 'slider', 'تغير تكلفة العملة الأجنبية %', -30, 30, 0, key='impact_fx')
    case_context(code,amount,fx)
    st.caption('الصناعة ومبلغ الاستثمار وسعر الصرف مشتركة مع صفحات تحليل الاستثمار والتمويل والتقارير؛ ويمكن تعديلها في أي منها.')
    with st.expander('تفاصيل الحزمة وتعديل افتراضات ما بعد التدخل'):
        st.dataframe(pd.DataFrame(rows),hide_index=True)
        constraint_editor(code)
    title('1 | ماذا تغير في القيود نتيجة السياسة؟')
    show_comparison(resource_table(c,code,st.session_state.policy_assumptions))
    st.caption('تكلفة الحزمة تشمل الصناعة المختارة والقطاعات الأخرى ذات افتراضات ما بعد التدخل المحفوظة؛ وهي نفس نطاق المقارنة الاقتصادية.')
    costs=totals(rows)
    st.metric('الإنفاق المباشر المخطط (مليار دينار)',f"{costs['direct']:,.2f}")
    if not rows: st.info('لا توجد حزمة لهذه الصناعة. يمكن اختبار الافتراضات فقط أو الانتقال إلى تصميم الحزمة.')
    changes=[dict(sector=k,field=f,value=v) for k,fs in st.session_state.policy_assumptions.items() for f,v in fs.items()]
    evidence=st.session_state.policy_evidence.get(code,'')
    before,after=before_after(m,c,changes,code,amount,fx,st.session_state.govcap)
    delta=after['effects']-before['effects']
    title('2 | ما الأثر الاقتصادي الإضافي للحزمة عند ثبات الاستثمار المطلوب؟')
    a,b,c3=st.columns(3)
    a.metric('القيمة المضافة قبل (مليار)',f"{before['effects'][1]/1000:,.2f}")
    b.metric('القيمة المضافة بعد (مليار)',f"{after['effects'][1]/1000:,.2f}")
    c3.metric('الأثر الإضافي (مليار)',f"{delta[1]/1000:,.2f}")
    d=comparison_table(before,after)
    show_comparison(d)
    after_config=configurations(m,c,st.session_state.policy_assumptions,MODES[1])[0][1]
    binding=[]
    for label,config in [(MODES[0],c),(MODES[1],after_config)]:
        reason,scale=binding_constraints(m,config,code,amount,fx,st.session_state.govcap)
        binding.append({'السيناريو':label,'القيد الحاكم للتنفيذ':reason,'نسبة التنفيذ %':scale*100})
    st.dataframe(pd.DataFrame(binding),hide_index=True,width='stretch')
    if np.allclose(delta,0): st.info('لا يظهر أثر إضافي في هذا السيناريو. افحص ثبات التمويل أو القيود الملزمة في القطاعات المرتبطة أو عدم تغير المعاملات؛ لا يعني ذلك انعدام كل المنافع الواقعية للسياسة.')
    st.caption('هذه مقارنة لنفس الاستثمار المطلوب، لا أثر مستقل لإنفاق الحزمة. الفرق لا يضاف مرة أخرى إلى نتيجة ما بعد السياسة. تشمل المقارنة افتراضات جميع القطاعات المحفوظة.')
    if costs['direct']>0:
        st.caption(f"فرق القيمة المضافة / الإنفاق المباشر = {delta[1]/(costs['direct']*1000):.4f}؛ نسبة ساكنة استرشادية وليست عائداً سنوياً أو مالياً.")
    d['مبررات الافتراضات']=evidence
    download(d,'policy_impact.csv')
    download(pd.DataFrame(changes,columns=['sector','field','value']),'policy_assumptions.csv')
    st.button('التالي: أثر الاستثمار قبل وبعد السياسة',type='primary',key='impact_next',on_click=navigate,args=('المحاكاة القطاعية',))
elif p == 'تصميم حزمة السياسات':
    code = sector('policy_sector')
    diagnosis = st.session_state.diagnoses.get(code, {x: 50 for x in issues})
    title('التحديات والأدوات المقترحة وفق تشخيص الصناعة')
    st.caption('تظهر الأدوات المرتبطة بالمشكلات المرتفعة أو الحرجة (درجة الحدة 61 فأعلى). يجب حفظ التشخيص أولاً من صفحة تشخيص القطاعات.')
    suggestions = proposals(diagnosis)
    if suggestions.empty:
        st.info('لا توجد تحديات مرتفعة أو حرجة في التشخيص الحالي. عدّل تشخيص الصناعة أولاً.')
    else:
        st.dataframe(suggestions, hide_index=True, width='stretch')
        chosen = st.selectbox('الإجراء المقترح', suggestions['الإجراء'].tolist())
        match = suggestions.loc[suggestions['الإجراء'] == chosen].iloc[0]
        c1, c2 = st.columns(2)
        cost = c1.number_input('التكلفة التقديرية (مليار دينار عراقي)', min_value=0.0, value=0.0, step=1.0, key='policy_cost')
        kind = 'إنفاق مباشر'
        c2.caption('التكلفة: إنفاق مباشر')
        with st.expander('توصيف التنفيذ والمسؤوليات (اختياري)',expanded=False):
            owner=st.text_area('الجهة المسؤولة والشركاء',key='policy_owner',max_chars=500)
            description=st.text_area('آلية التنفيذ والمخرجات المتوقعة',key='policy_description',max_chars=2000)
        if st.button('➕ إضافة الإجراء إلى الحزمة', type='primary'):
            row = {'sector': code, 'constraint': match['المشكلة'], 'instrument': chosen, 'cost': cost, 'kind': kind, 'owner': owner, 'description': description}
            try:
                validate_row(row)
                if any((r['sector'] == code and r['instrument'] == chosen for r in st.session_state.policy_rows)):
                    st.warning('الإجراء مضاف بالفعل لهذه الصناعة.')
                else:
                    st.session_state.policy_rows.append(row)
                    st.success('تمت إضافة الإجراء.')
            except ValueError as exc:
                st.error(str(exc))
    title('حزمة السياسات المحفوظة في الجلسة')
    current = [r for r in st.session_state.policy_rows if r['sector'] == code]
    if current:
        d = pd.DataFrame(current)
        st.dataframe(d.rename(columns={'sector': 'القطاع', 'constraint': 'المشكلة', 'instrument': 'الإجراء', 'cost': 'التكلفة (مليار د.ع)', 'kind': 'نوع الالتزام','owner':'الجهة المسؤولة والشركاء','description':'آلية التنفيذ'}), hide_index=True, width='stretch')
        remove = st.selectbox('حذف إجراء', range(len(current)), format_func=lambda i: current[i]['instrument'], key='policy_remove')
        if st.button('حذف الإجراء المحدد'):
            st.session_state.policy_rows.remove(current[remove])
            st.rerun()
    else:
        st.info('لم تتم إضافة أي إجراء لهذه الصناعة بعد.')
    sector_total = totals(st.session_state.policy_rows, code)
    all_total = totals(st.session_state.policy_rows)
    a, c3 = st.columns(2)
    a.metric('الإنفاق المباشر للصناعة (مليار د.ع)', f"{sector_total['direct']:,.2f}")
    c3.metric('التمويل المباشر لكل الصناعات (مليار د.ع)', f"{all_total['direct']:,.2f}")
    st.caption('التكاليف يُدخلها المستخدم؛ لا توجد تكاليف عراقية معتمدة مسبقاً.')
    constraint_editor(code)
    title('أثر الاستثمار في السيناريو المختار')
    amount=page_input(st,'number_input','الاستثمار المطلوب للمقارنة (مليون دينار)',min_value=1.,value=float(st.session_state.shock),key='design_amount')
    fx=page_input(st,'slider','تغير تكلفة العملة الأجنبية %',-30,30,0,1,key='design_fx')
    preview=[]
    for label,config in configurations(m,c,st.session_state.policy_assumptions,mode):
        result=run(m,config,np.eye(len(m['codes']))[m['codes'].index(code)]*amount,fx=fx,govcap=st.session_state.govcap)
        preview.append(result)
    table=comparison_table(preview[0],preview[-1])
    if len(preview)==1:
        table=table.iloc[[0]].copy(); table['السيناريو']=mode
    with st.expander('معاينة نتائج الاستثمار',expanded=False):
        show_comparison(table)
        download(table,'policy_design_simulation.csv')
    st.button('انتقل إلى أثر السياسات',key='design_next',type='primary',on_click=navigate,args=('أثر حزمة السياسات',))
    payload = {'version': 'IIPS-v4-policy-packages', 'unit': 'billion IQD', 'policies': st.session_state.policy_rows}
    st.download_button('💾 حفظ حزم السياسات (JSON)', json.dumps(payload, ensure_ascii=False, indent=2).encode('utf-8'), 'IIPS_Policy_Packages.json', mime='application/json')
    upload = st.file_uploader('استرجاع حزم محفوظة (JSON)', type=['json'], key='policy_upload')
    if upload and st.button('استرجاع الحزمة من الملف'):
        try:
            imported = json.load(upload)
            if not isinstance(imported, dict) or imported.get('unit') != 'billion IQD' or (not isinstance(imported.get('policies'), list)):
                raise ValueError('وحدة التكلفة أو بنية الملف غير صالحة')
            seen = set()
            clean_rows = []
            for row in imported['policies']:
                if legacy_credit_row(row): continue
                if not isinstance(row, dict):
                    raise ValueError('بنية الإجراء غير صالحة')
                validate_row(row)
                if not all(isinstance(row[k], str) for k in ('sector', 'constraint', 'instrument', 'kind')):
                    raise ValueError('حقول الإجراء النصية غير صالحة')
                if row['instrument'] not in INSTRUMENTS.get(row['constraint'], []):
                    raise ValueError('الإجراء غير مطابق لقائمة الأدوات المعتمدة')
                if row['sector'] not in codes or row['constraint'] not in issues or (row['sector'], row['instrument']) in seen:
                    raise ValueError('قطاع أو مشكلة غير صالحة أو إجراء مكرر')
                seen.add((row['sector'], row['instrument']))
                clean_rows.append({k: (float(row[k]) if k == 'cost' else row[k]) for k in ('sector', 'constraint', 'instrument', 'cost', 'kind', 'owner','description') if k in row})
            st.session_state.policy_rows = clean_rows
            st.success('تم استرجاع الحزم بنجاح.')
            st.rerun()
        except (ValueError, KeyError, TypeError, UnicodeDecodeError) as exc:
            st.error(f'ملف غير صالح: {exc}')
elif p == 'المحاكاة القطاعية':
    code = sector('sim')
    amount = page_input(st, 'number_input', 'الصدمة الاستثمارية (مليون د.ع)', min_value=1.0, value=float(st.session_state.shock), step=100000.0)
    fx = page_input(st, 'slider', 'تغير تكلفة العملة الأجنبية %', -30, 30, 0, 1)
    case_context(code,amount,fx)
    j = codes.index(code)
    g=gap(); frames=[]; results=[]
    st.caption('نفس مبلغ الاستثمار وسعر الصرف في السيناريوهين. المخرجات تغيرات مستوى النشاط وليست مجموع الفترة.')
    for label,config in configs:
        e=effects(amount,fx,config)[j]; share=contributions(e,g)
        frames.append(pd.DataFrame({'السيناريو':label,'المؤشر':goals,'أثر الصدمة':e,'فجوة الهدف الوطني':g,'المساهمة في الهدف الوطني %':[share[k] if g[k]>0 else np.nan for k in range(5)]}))
        result=run(m,config,np.eye(15)[idx[j]]*amount,fx=fx,govcap=st.session_state.govcap)
        results.append(result)
        st.metric(label+' — نسبة تنفيذ الاستثمار',f"{result['scale']:.2%}")
        reason,_=binding_constraints(m,config,code,amount,fx,st.session_state.govcap)
        st.caption(label+' | القيد الحاكم: '+reason)
    d=pd.concat(frames,ignore_index=True)
    title('الاستثمار ← الأثر والمساهمة في الأهداف الوطنية')
    if len(results)==2:
        if np.allclose(results[0]['effects'],results[1]['effects']):
            st.info('لا فرق محسوب عند المدخلات الحالية. إذا كان التنفيذ 100% في السيناريوهين، فإن تخفيف قيود غير ملزمة لا يزيد حجم الاستثمار. راجع مبلغ الحالة والسقف أو افتراضات السياسة.')
        comp=comparison_table(*results); show_comparison(comp); download(comp,'investment_comparison.csv')
    elif results:
        comp=comparison_table(results[0],results[0]).iloc[[0]].copy(); comp['السيناريو']=configs[0][0]; show_comparison(comp); download(comp,'investment_comparison.csv')
    st.caption('المساهمة في فجوات الأهداف الوطنية (%)')
    share_table=d.pivot(index='السيناريو',columns='المؤشر',values='المساهمة في الهدف الوطني %').reindex(d['السيناريو'].unique()).reset_index()
    if len(share_table)==2: share_table=pd.concat([share_table,pd.DataFrame([{'السيناريو':'الفرق (نقطة مئوية)',**(share_table.iloc[1,1:]-share_table.iloc[0,1:]).to_dict()}])],ignore_index=True)
    show_comparison(share_table)
    if len(frames)==2:
        delta_table=pd.DataFrame({'المؤشر':goals,'الأثر الإضافي':frames[1]['أثر الصدمة']-frames[0]['أثر الصدمة']})
        delta_table['الدلالة الزمنية']=TIME_SCOPE
        download(delta_table,'simulation_difference.csv')
    st.plotly_chart(px.bar(d,x='المؤشر',y='المساهمة في الهدف الوطني %',color='السيناريو',barmode='group'),width='stretch')
    d['الدلالة الزمنية']=TIME_SCOPE
    download(d,'simulation.csv')
elif p == 'التخطيط العكسي':
    code = sector('reverse')
    j = page_input(st, 'selectbox', 'الهدف', range(5), format_func=lambda k: goals[k])
    desired = page_input(st, 'number_input', 'مقدار الزيادة/الخفض المطلوب باتجاه الهدف', min_value=0.001, value=1000.0)
    fx = page_input(st, 'slider', 'تغير تكلفة العملة الأجنبية %', -30, 30, 0, 1)
    title('الهدف ← الاستثمار المطلوب')
    for label,config in configs:
        st.subheader(label)
        answer=reverse(m,config,code,j,desired,fx,st.session_state.govcap)
        if answer is None:
            st.error('لا يتحقق الهدف بهذا النوع من الصدمة وفق معاملات النموذج.')
            continue
        required,result,achieved=answer
        st.metric('الاستثمار النظري (مليون د.ع)',f'{required:,.2f}')
        st.metric('الأثر بعد القيود',f'{achieved:,.2f}')
        if achieved+1e-6<desired:
            st.warning('الهدف غير قابل للتحقيق ضمن قيود المحرك بهذا الاستثمار.')
        else:
            st.success('الهدف متحقق ضمن قيود المحرك.')
        st.dataframe(pd.DataFrame({'المؤشر':goals,'الأثر المصاحب':result['effects']}),hide_index=True,width='stretch')
    st.caption('حساب ساكن ولا يمثل خطة إنشاء وتشغيل متعددة السنوات.')
elif p == 'المفاضلة بين القطاعات':
    rank_amount = page_input(st,'number_input','الصدمة الموحدة لكل صناعة (مليون د.ع)',min_value=1.0,value=float(st.session_state.shock),step=100000.0,key='ranking_amount')
    st.caption('صدمة المفاضلة مستقلة عن مبلغ استثمار الحالة القطاعية؛ لا تستبدله.')
    title('أوزان وطنية موحدة لجميع الصناعات')
    w = []
    for j, col in enumerate(st.columns(5)):
        w.append(col.number_input('وزن ' + goals[j] + ' %', 0.0, 100.0, float(st.session_state.weights[j]), 5.0, key='w' + str(j)))
    st.session_state.weights = w
    st.metric('مجموع الأوزان', f'{sum(w):.1f}%')
    if not np.isclose(sum(w), 100):
        st.error('مجموع الأوزان يجب أن يساوي 100%.')
    elif any((gap() <= 0) & (np.array(w) > 0)):
        st.error('توجد فجوة هدف غير موجبة لمؤشر ذي وزن موجب.')
    else:
        frames=[]
        for label,config in configs:
            r,_,_=ranking(amount=rank_amount,config=config)
            r.insert(0,'الترتيب',np.arange(1,len(r)+1)); r.insert(0,'السيناريو',label); frames.append(r)
        r=pd.concat(frames,ignore_index=True)
        st.dataframe(r, hide_index=True, width='stretch')
        if len(frames)==2:
            dif=frames[0][['الرمز','الصناعة','الترتيب','المؤشر المركب']].merge(frames[1][['الرمز','الترتيب','المؤشر المركب']],on='الرمز',suffixes=(' قبل',' بعد'))
            dif['تحسن الترتيب']=dif['الترتيب قبل']-dif['الترتيب بعد']; dif['فرق المؤشر']=dif['المؤشر المركب بعد']-dif['المؤشر المركب قبل']
            st.dataframe(dif,hide_index=True,width='stretch'); download(dif,'ranking_difference.csv')
        f = px.bar(r, x='المؤشر المركب', y='الصناعة', orientation='h', color='السيناريو', barmode='group')
        f.update_layout(yaxis={'categoryorder': 'total ascending'}, coloraxis_showscale=False)
        st.plotly_chart(f, width='stretch')
        download(r, 'ranking.csv')
elif p == 'حساسية سعر الصرف':
    amount = page_input(st, 'number_input', 'صدمة موحدة (مليون د.ع)', min_value=1.0, value=float(st.session_state.shock), step=100000.0)
    scenarios = page_input(st, 'multiselect', 'تغير تكلفة العملة الأجنبية %', [-30, -20, -10, -5, 0, 5, 10, 20, 30], default=[-10, 0, 10, 20])
    rows = []
    for fx in scenarios:
        for label,config in configs:
            r,_,_=ranking(amount,fx,config)
            if r['المؤشر المركب'].isna().all(): continue
            for j,(_,row) in enumerate(r.iterrows(),1):
                rows.append({'السيناريو':label,'تغير سعر الصرف %':fx,'الصناعة':row['الصناعة'],'المؤشر المركب':row['المؤشر المركب'],'الترتيب':j})
    if rows:
        d = pd.DataFrame(rows)
        st.dataframe(d, hide_index=True, width='stretch')
        st.plotly_chart(px.line(d, x='تغير سعر الصرف %', y='المؤشر المركب', color='الصناعة', line_dash='السيناريو', markers=True), width='stretch')
        download(d, 'fx.csv')
    if not rows:
        st.warning('لا توجد نتائج ترتيب صالحة؛ تحقق من الأوزان وفجوات الأهداف والسيناريوهات.')
    st.caption('تستخدم المحاكاة معاملات المحتوى المستورد وتمرير سعر الصرف من النموذج.')
elif p == 'التمويل':
    title('الإطار التمويلي المتكامل — مليار دينار عراقي')
    invcode=sector('finance_investment')
    amount=page_input(st,'number_input','الاستثمار الأولي المطلوب (مليون دينار)',min_value=1.,value=float(st.session_state.shock),key='finance_amount')
    fx=page_input(st,'slider','تغير تكلفة العملة الأجنبية %',-30,30,0,1,key='finance_fx')
    case_context(invcode,amount,fx)
    summary=totals([r for r in st.session_state.policy_rows if r['sector'] in ({invcode} | set(st.session_state.policy_assumptions))])
    st.caption('تكلفة الحزمة تشمل الصناعة المختارة والقطاعات ذات افتراضات ما بعد التدخل المحفوظة. تمويل الاستثمار الأولي مقيد بالسقف في إعدادات المحاكاة؛ السقف المالي الشامل أدناه اختبار مستقل وليس قيداً آلياً للمحرك.')
    st.metric('الإنفاق المباشر للحزمة (مليار)',f"{summary['direct']:,.2f}")
    title('مصادر تمويل السياسات والاستثمار التابع')
    labels=['حكومي','خاص','تنموي']; pp=[]; dp=[]; overlap=[]; confirmed=[]
    for k,label in enumerate(labels):
        cols=st.columns(4)
        pp.append(page_input(cols[0],'number_input',label+' — حصة السياسة %',0,100,[30,50,20][k],key=['حكومي %','خاص %','تنموي %'][k]))
        dp.append(page_input(cols[1],'number_input',label+' — حصة التابع %',0,100,0))
        overlap.append(page_input(cols[2],'number_input',label+' — تكلفة متداخلة (مليار)',min_value=0.,value=0.))
        confirmed.append(page_input(cols[3],'number_input',label+' — تمويل مؤكد (مليار)',min_value=0.,value=0.))
    st.caption('أدخل فقط التكاليف التي سبق احتسابها وتمويلها من المصدر نفسه. التمويل المؤكد مستقل عن الحصص المخططة؛ صفر يعني لم يُدخل التزام مؤكد.')
    cap=page_input(st,'number_input','السقف الحكومي الشامل (مليار؛ صفر = غير محدد)',min_value=0.,value=0.)
    frames=[]; finance_summary=[]
    for label,config in configs:
        st.subheader(label)
        alloc=np.zeros(15); alloc[m['codes'].index(invcode)]=amount
        investment=run(m,config,alloc,fx=fx,govcap=st.session_state.govcap)
        st.metric('الاستثمار الأولي المطلوب (مليار)',f'{amount/1000:,.2f}')
        st.metric('الاستثمار الأولي الممكن (مليار)',f"{investment['primary']/1000:,.2f}")
        st.metric('الاستثمار الأولي غير المنفذ (مليار)',f"{(amount-investment['primary'])/1000:,.2f}")
        direct=summary['direct'] if label==MODES[1] else 0.
        try:
            f=funding(investment,direct,pp,dp,overlap if label==MODES[1] else [0]*3,cap or None,confirmed)
        except ValueError as exc:
            st.error(str(exc)); continue
        d=pd.DataFrame({'السيناريو':label,'المصدر':labels+['تابع غير موزع'],'الاستثمار الأولي':[*f['primary'],0.],'الاستثمار التابع':[*f['dependent'],f['unallocated']],'تكلفة السياسة':[*f['policy'],0.],'التداخل المستبعد':[*f['overlap'],0.],'الاحتياج الصافي':[*f['net'],f['unallocated']],'التمويل المؤكد':[*confirmed,0.],'الفجوة':[*f['gaps'],f['unallocated']]})
        frames.append(d); st.dataframe(d,hide_index=True,width='stretch')
        finance_summary.append({'السيناريو':label,'الاستثمار الأولي':investment['primary']/1000,'الاستثمار التابع':investment['complementary']/1000,'تكلفة السياسة الصافية':direct-sum(f['overlap']),'إجمالي الاحتياج':f['total'],'الفجوة التمويلية':f['gap'],'التمويل الحكومي':f['public']})
        st.metric('إجمالي الاحتياج الصافي للاستثمار الممكن والسياسة',f"{f['total']:,.2f}")
        st.metric('الفجوة التمويلية حسب المصادر',f"{f['gap']:,.2f}")
        st.metric('التمويل الحكومي المخطط',f"{f['public']:,.2f}")
        if f['remaining'] is not None:
            st.metric('المتبقي من السقف الشامل',f"{f['remaining']:,.2f}")
            if f['remaining']<0: st.warning('تجاوز السقف الشامل؛ عدّل التمويل أو الحزمة أو الاستثمار ثم أعد المحاكاة.')
    if finance_summary:
        ft=pd.DataFrame(finance_summary)
        if len(ft)==2: ft=pd.concat([ft,pd.DataFrame([{'السيناريو':'الفرق بعد - قبل',**(ft.iloc[1,1:]-ft.iloc[0,1:]).to_dict()}])],ignore_index=True)
        title('مقارنة الاحتياجات التمويلية')
        show_comparison(ft); download(ft,'finance_comparison.csv')
    if frames: download(pd.concat(frames,ignore_index=True),'finance.csv')
    st.caption('الاستثمار غير المنفذ لا يدخل احتياج السيناريو الممكن. لا تشمل المصفوفة موازنة سنوية أو القيمة الحالية.')
elif p == 'التقارير':
    title('نتائج المحاكاة: عرض مباشر وتنزيل PDF')
    report_sector = page_input(st, 'selectbox', 'اختر القطاع لعرض نتائج المحاكاة', codes, index=codes.index('S07') if 'S07' in codes else 0, format_func=lambda x: names[codes.index(x)], key='report_sector')
    report_amount = page_input(st, 'number_input', 'الاستثمار المطلوب للتقرير (مليون دينار)', min_value=1.0, value=float(st.session_state.shock), key='report_amount')
    report_fx = page_input(st, 'slider', 'تغير تكلفة العملة الأجنبية للتقرير %', -30, 30, 0, 1, key='report_fx')
    case_context(report_sector,report_amount,report_fx)
    allocation = np.zeros(len(m['codes']))
    allocation[m['codes'].index(report_sector)] = report_amount
    report_results=[]
    for label,config in configs:
        report_results.append(run(m,config,allocation,fx=report_fx,govcap=st.session_state.govcap))
    report_table=comparison_table(report_results[0],report_results[-1])
    if len(report_results)==1:
        report_table=report_table.iloc[[0]].copy(); report_table['السيناريو']=configs[0][0]
    show_comparison(report_table)
    selected_policies=[x for x in st.session_state.policy_rows if x.get('sector') in ({report_sector} | set(st.session_state.policy_assumptions))]
    st.subheader('إجراءات السياسة الصناعية وتكاليفها')
    if selected_policies:
        st.dataframe(pd.DataFrame(selected_policies), hide_index=True, width='stretch')
    else:
        st.info('لم تُدخل حزمة سياسات لهذا القطاع بعد.')
    report_costs = totals(selected_policies)
    st.metric('الإنفاق المباشر (مليار دينار)', f"{report_costs['direct']:,.2f}")
    st.caption('المؤشرات النقدية بمليار دينار، والعمالة وظائف. تكاليف الحزمة المعروضة هي الحزمة المخططة؛ في السيناريو المرجعي لا تُعامل كتكاليف منفذة. لاحتساب الاحتياج الصافي راجع صفحة التمويل.')
    if st.button('إنشاء تقرير PDF'):
        try:
            pdf_bytes = pdf_report(names[codes.index(report_sector)]+' | '+mode, st.session_state.base_year, st.session_state.target_year, report_amount, report_table, selected_policies, report_costs['direct'])
            st.download_button('⬇ تنزيل تقرير المحاكاة PDF', pdf_bytes, file_name='IIPS_Simulation_Report.pdf', mime='application/pdf', key='pdf_report_download', on_click='ignore')
        except Exception:
            logging.exception('PDF export failed')
            st.error('تعذر إنشاء PDF. تحقق من مكتبات النظام والخطوط؛ لا يزال تصدير CSV وExcel متاحاً.')
    report_table['الدلالة الزمنية']=TIME_SCOPE
    st.download_button('⬇ تنزيل نتائج المحاكاة CSV', report_table.to_csv(index=False).encode('utf-8-sig'), file_name='IIPS_Simulation_Results.csv', mime='text/csv')
    title('الجداول التحليلية والتقرير الشامل Excel')
    ranking_frames=[]
    for label,config in configs:
        r,_,_=ranking(amount=st.session_state.page_values.get('المفاضلة بين القطاعات|ranking_amount',report_amount),config=config); r.insert(0,'السيناريو',label); ranking_frames.append(r)
    r=pd.concat(ranking_frames,ignore_index=True)
    t = pd.DataFrame({'المؤشر': goals, 'قيمة الأساس': base, 'المستهدف': st.session_state.targets, 'فجوة الهدف': gap(), 'الوزن %': st.session_state.weights})
    st.dataframe(t, hide_index=True, width='stretch')
    st.dataframe(r, hide_index=True, width='stretch')
    b = io.BytesIO()
    with pd.ExcelWriter(b, engine='openpyxl') as writer:
        pd.DataFrame({'تنبيه منهجي': [NOTICE,TIME_NOTE]}).to_excel(writer, sheet_name='Notes', index=False)
        pd.DataFrame([{'المدخل':k.split('|',1)[1],'القيمة':v} for k,v in st.session_state.page_values.items() if k.startswith('التمويل|')],columns=['المدخل','القيمة']).to_excel(writer,sheet_name='FinanceInputs',index=False)
        c.to_excel(writer, sheet_name='SectorSettings', index=False)
        configurations(m,c,st.session_state.policy_assumptions,MODES[1])[0][1].to_excel(writer,sheet_name='AfterSettings',index=False)
        pd.DataFrame({'السيناريو':[mode],'الاستثمار المطلوب (مليون دينار)':[report_amount],'تغير سعر الصرف %':[report_fx],'الصناعة':[report_sector],'صدمة المفاضلة (مليون دينار)':[st.session_state.page_values.get('المفاضلة بين القطاعات|ranking_amount',report_amount)]}).to_excel(writer,sheet_name='Scenario',index=False)
        resource_table(c,report_sector,st.session_state.policy_assumptions).to_excel(writer,sheet_name='ResourceComparison',index=False)
        report_table.to_excel(writer, sheet_name='Simulation', index=False)
        pd.DataFrame([{'sector': k, 'field': f, 'value': v} for k, fields in st.session_state.policy_assumptions.items() for f, v in fields.items()], columns=['sector', 'field', 'value']).to_excel(writer, sheet_name='PolicyAssumptions', index=False)
        evidence_df = pd.DataFrame([{'sector': k, 'evidence': v} for k, v in st.session_state.policy_evidence.items()], columns=['sector', 'evidence'])
        evidence_df['evidence'] = evidence_df['evidence'].map(lambda x: "'" + x if x.startswith(('=', '+', '-', '@')) else x)
        evidence_df.to_excel(writer, sheet_name='PolicyEvidence', index=False)
        t.to_excel(writer, sheet_name='Targets', index=False)
        r.to_excel(writer, sheet_name='Ranking', index=False)
        policy_df=pd.DataFrame(st.session_state.policy_rows, columns=['sector','constraint','instrument','cost','kind','owner','description'])
        for field in ('owner','description'):
            policy_df[field]=policy_df[field].map(lambda v: "'"+v if isinstance(v,str) and v.startswith(('=', '+', '-', '@')) else v)
        policy_df.to_excel(writer, sheet_name='PolicyPackages', index=False)
        pd.DataFrame([{'sector': code, 'issue': issue, 'severity': st.session_state.diagnoses.get(code, {}).get(issue, 50)} for code in codes for issue in issues]).to_excel(writer, sheet_name='Diagnosis', index=False)
    st.download_button('⬇ تنزيل التقرير Excel', b.getvalue(), 'IIPS_Report.xlsx')

elif p == 'إدارة المشروعات':
    title('إدارة المشروعات')
    training_panel(st,'projects_training')
    st.info('استرجع مشروعاً محفوظاً أدناه أو نزّل المشروع الحالي من زر الحفظ.')
    saved_project = st.file_uploader('استرجاع مشروع محفوظ (JSON)', type=['json'], key='restore_project_file')
    if st.button('استرجاع المشروع', key='restore_project_btn'):
        if saved_project is None:
            st.warning('اختر ملف المشروع أولاً.')
        else:
            try:
                raw, new_model, new_state = restore_project(saved_project.getvalue())
            except Exception as exc:
                st.error(f'تعذر استرجاع المشروع: {exc}')
            else:
                normalize_case_inputs(new_state)
                st.session_state.update(new_state)
                st.session_state.active_model = new_model
                st.session_state.workbook_bytes = raw
                clear_widget_state()
                st.rerun()
    confirm_reset=st.checkbox('حفظت نسخة من مشروعي وأوافق على إعادة الضبط',key='confirm_reset')
    if st.button('بدء مشروع جديد — إعادة ضبط البيانات',key='new_project',disabled=not confirm_reset) and confirm_reset: reset_demo()
elif p == 'تحديث قاعدة البيانات':
    title('تحديث ملف بيانات النموذج')
    st.info('نزّل ملف البيانات الحالي، وعدّل القيم مع الحفاظ على أسماء الأوراق ورموز القطاعات وترتيبها ووحدات القياس. احفظ الملف بعد إعادة حساب الصيغ في Excel قبل رفعه.')
    st.download_button('تنزيل ملف البيانات الحالي Excel', active_book(), 'IIPS_Database.xlsx', mime='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet', on_click='ignore')
    uploaded = st.file_uploader('رفع ملف البيانات المحدث (.xlsx)', type=['xlsx'], key='database_upload')
    st.caption('تحديث البيانات يعيد حساب المؤشرات ويعيد ضبط المستهدفات وإعدادات القطاعات وافتراضات أثر السياسات بما يتناسب مع البيانات الجديدة. تبقى حزم السياسات والتشخيص محفوظة؛ راجع ملاءمتها للبيانات المحدثة.')
    confirm = st.checkbox('أوافق على إعادة ضبط المدخلات المرتبطة بقاعدة البيانات', key='confirm_database')
    if st.button('اعتماد قاعدة البيانات المحدثة', disabled=not confirm, key='apply_database'):
        if uploaded is None or not confirm:
            st.warning('اختر الملف وأكد التحديث أولاً.')
        else:
            try:
                raw = uploaded.getvalue()
                new_model = checked_model(raw)
            except Exception as exc:
                st.error(f'لم يتم اعتماد الملف، والبيانات الحالية محفوظة: {exc}')
            else:
                st.session_state.active_model = new_model
                st.session_state.workbook_bytes = raw
                st.session_state.sector_config = defaults(new_model)
                st.session_state.targets = (baseline(new_model)*np.array([1.2,1.3,1.5,.8,1.19])).tolist()
                st.session_state.policy_assumptions = {}
                st.session_state.policy_evidence = {}
                st.session_state.page_values = {}
                clear_widget_state()
                st.rerun()
    st.caption('البيانات المحدثة تخص جلسة المستخدم؛ لحفظها بصورة دائمة نزّل المشروع من زر الحفظ أدناه. لا يتم تعديل مستودع GitHub تلقائياً.')

if p != MENU[0]:
    # Navigation is separate from analysis state and does not overwrite the baseline.
    nav1,nav2=st.columns(2)
    position=menu.index(p)
    if position>0: nav1.button('السابق: '+PAGE_LABELS[menu[position-1]],key='workflow_prev',on_click=navigate,args=(menu[position-1],))
    if position<len(menu)-1: nav2.button('التالي: '+PAGE_LABELS[menu[position+1]],key='workflow_next',on_click=navigate,args=(menu[position+1],))
    st.caption(NOTICE)
    # Portable snapshot on every page, after current controls have been read.
    title('حفظ التغييرات واسترجاعها')
    st.caption('يحفظ ملف المشروع قاعدة البيانات الحالية وجميع المدخلات والإعدادات وحزم السياسات. احتفظ بالملف لاسترجاعه من إدارة المشروعات في أي جلسة لاحقة. لا تحفظ المنصة الملفات على خادم مشترك.')
    if valid_weights(st.session_state.weights):
        st.download_button('حفظ التغييرات — تنزيل المشروع', dump_project(st.session_state, active_book()), 'IIPS_Project.json', mime='application/json', key='save_project_'+p, on_click='ignore')
    else:
        st.warning('صحح مجموع الأوزان إلى 100% قبل حفظ المشروع.')
