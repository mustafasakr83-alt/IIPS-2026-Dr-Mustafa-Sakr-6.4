import json, runpy, sys, io
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from training_cases import CASES,case_bytes,load_case
from workflow import normalize_case_inputs
from scenario import before_after
from test_interface import StubUI
ROOT=Path(__file__).parent

def test_reproduce_screenshot():
    _,m,s=load_case('الغذائية — الحل المتكامل')
    changes=[dict(sector=k,field=f,value=v) for k,fs in s['policy_assumptions'].items() for f,v in fs.items()]
    b,a=before_after(m,s['sector_config'],changes,'S04',2_500_000,0,s['govcap'])
    assert b['scale']==a['scale']==1
    assert np.allclose(b['effects'],a['effects'])
    assert b['effects'][1]/1000==pytest.approx(1843.92,abs=.01)
    assert b['effects'][0]/1000==pytest.approx(3332.61,abs=.01)
    assert b['complementary']/1000==pytest.approx(689.79,abs=.01)

@pytest.mark.parametrize('label',list(CASES))
def test_snapshot_consistency(label):
    raw,m,s=load_case(label)
    assert json.loads(case_bytes(label))==json.loads((ROOT/'Training_Projects'/CASES[label]).read_bytes())
    v=s['page_values']; assert v['global|training_amount']==s['shock']==v['global|case_amount']
    assert v['global|training_sector']==v['global|case_sector']
    s['shock']=12345; normalize_case_inputs(s); assert s['shock']==v['global|case_amount']

@pytest.mark.parametrize('label',[x for x in CASES if 'الحل المتكامل' in x or CASES[x]=='S06_linked_resources.json'])
def test_loaded_case_pages(label,monkeypatch):
    raw,m,s=load_case(label); amount=s['shock']; ui=StubUI('أثر حزمة السياسات')
    ui.session_state.update(s); ui.session_state.update(active_model=m,workbook_bytes=raw,demo_loaded=True)
    monkeypatch.setitem(sys.modules,'streamlit',ui)
    def page(p,choices=None):
        ui.session_state.workflow_page=p; ui.choices=choices or {}; runpy.run_path(str(ROOT/'streamlit_app.py'),run_name='__main__')
    page('أثر حزمة السياسات'); a=pd.read_csv(io.BytesIO(ui.downloads['policy_impact.csv']))
    page('المفاضلة بين القطاعات',{'الصدمة الموحدة لكل صناعة (مليون د.ع)':2500000.0})
    assert ui.session_state.shock==amount
    page('المحاكاة القطاعية'); b=pd.read_csv(io.BytesIO(ui.downloads['investment_comparison.csv']))
    page('التقارير'); c=pd.read_csv(io.BytesIO(ui.downloads['IIPS_Simulation_Results.csv']))
    for name in b.columns:
        if name=='السيناريو': assert list(a[name])==list(b[name])==list(c[name])
        else: assert np.allclose(a[name],b[name]) and np.allclose(b[name],c[name])
    assert b.iloc[2]['القيمة المضافة (مليار دينار)']>0
    assert ui.session_state.shock==amount
