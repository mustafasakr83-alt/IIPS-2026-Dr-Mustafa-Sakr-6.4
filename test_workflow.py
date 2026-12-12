from pathlib import Path
import numpy as np
import pytest
from workflow import MENU,shared_token,legacy_value,comparison_table,binding_constraints,TIME_NOTE
from project_store import restore_project,dump_project
from model2 import run
from integrated import configurations,MODES
ROOT=Path(__file__).resolve().parent

def test_menu_and_time():
    assert MENU[4:7]==['تصميم حزمة السياسات','أثر حزمة السياسات','المحاكاة القطاعية'] and len(set(MENU))==14
    assert 'لا تضرب' in TIME_NOTE

def test_shared_controls():
    assert shared_token('المحاكاة القطاعية','المحاكاة القطاعية|sim')=='global|case_sector'
    assert shared_token('التقارير','التقارير|report_amount')=='global|case_amount'
    assert shared_token('التمويل','التمويل|finance_fx')=='global|case_fx'
    assert shared_token('التخطيط العكسي','التخطيط العكسي|الهدف')=='التخطيط العكسي|الهدف'
    assert shared_token('حساسية سعر الصرف','حساسية سعر الصرف|صدمة موحدة (مليون د.ع)')=='حساسية سعر الصرف|صدمة موحدة (مليون د.ع)'
    assert legacy_value({'أثر حزمة السياسات|impact_amount':4e6,'التقارير|report_amount':1e6},'global|case_amount','التقارير|report_amount')==4e6

@pytest.mark.parametrize('code',['S04','S06','S07','S09'])
def test_case_binding_comparison_and_years(code):
    raw,m,s=restore_project((ROOT/'Training_Projects'/f'{code}_solution.json').read_bytes())
    v=s['page_values']; amount=legacy_value(v,'global|case_amount','unused'); fx=legacy_value(v,'global|case_fx','unused'); fx=0 if fx is None else fx
    a=np.eye(15)[m['codes'].index(code)]*amount
    rr=[]
    for label,c in configurations(m,s['sector_config'],s['policy_assumptions'],MODES[2]):
        r=run(m,c,a,fx=fx,govcap=s['govcap']); reason,scale=binding_constraints(m,c,code,amount,fx,s['govcap'])
        assert reason and np.isclose(scale,r['scale'])
        s['target_year']+=1
        assert np.array_equal(r['effects'],run(m,c,a,fx=fx,govcap=s['govcap'])['effects'])
        rr.append(r)
    table=comparison_table(*rr)
    assert np.isclose(table.iloc[2]['القيمة المضافة (مليار دينار)'],(rr[1]['effects'][1]-rr[0]['effects'][1])/1000)
    assert len(table)==3
    v['global|case_sector']=code;v['global|case_amount']=amount;v['global|case_fx']=fx
    _,_,restored=restore_project(dump_project(s,raw));assert restored['page_values']['global|case_amount']==amount

def test_shared_page_input_navigation(monkeypatch):
    import sys,runpy
    from test_interface import StubUI
    ui=StubUI('أثر حزمة السياسات',{'الصناعة':'S04','الاستثمار المطلوب (مليون دينار)':4000000.0,'تغير تكلفة العملة الأجنبية %':10})
    monkeypatch.setitem(sys.modules,'streamlit',ui)
    runpy.run_path(str(ROOT/'streamlit_app.py'),run_name='__main__')
    assert ui.session_state.page_values['global|case_amount']==4000000.0
    ui.page='المحاكاة القطاعية'; ui.session_state.workflow_page=ui.page; ui.choices={}
    runpy.run_path(str(ROOT/'streamlit_app.py'),run_name='__main__')
    assert ui.session_state.page_values['المحاكاة القطاعية|sim']=='S04'
    assert ui.session_state.page_values['المحاكاة القطاعية|الصدمة الاستثمارية (مليون د.ع)']==4000000.0
    assert ui.session_state.page_values['المحاكاة القطاعية|تغير تكلفة العملة الأجنبية %']==10
