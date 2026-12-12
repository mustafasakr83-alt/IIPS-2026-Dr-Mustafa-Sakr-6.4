import numpy as np
import pytest
from model2 import load_model,defaults,run,matrices
from integrated import MODES,configurations,resource_table,reverse,funding
from project_store import restore_project,dump_project
from pathlib import Path
@pytest.fixture(scope='module')
def mc():
    m=load_model();return m,defaults(m)
def test_modes(mc):
    m,c=mc; orig=c.copy(); ass={'S07':{'water':0},'S04':{'electricity':0}}
    a,b=configurations(m,c,ass,MODES[2]); assert c.equals(orig)
    assert b[1].loc[b[1].code=='S07','water'].iloc[0]==0
    assert b[1].loc[b[1].code=='S04','electricity'].iloc[0]==0
    assert configurations(m,c,{},MODES[1])[0][1].equals(c)
    assert resource_table(c,'S07',ass).iloc[2]['توافر المياه']==-c.loc[c.code=='S07','water'].iloc[0]
@pytest.mark.parametrize('fx',[-30,0,30])
def test_constraints(mc,fx):
    m,c=mc
    for _,config in configurations(m,c,{'S07':{'water':25,'government':35}},MODES[2]):
        for i in range(3,11):
            r=run(m,config,np.eye(15)[i]*1e7,fx=fx,govcap=100000)
            assert 0<=r['scale']<=1 and r['public']<=100000+1e-6
            assert np.all(r['x']<=matrices(m,config,fx)[1]+1e-6)
            assert np.isclose(r['primary'],r['public']+r['private']) and np.isclose(r['total_investment'],r['primary']+r['complementary'])
def test_funding():
    result={'public':300000,'private':700000,'complementary':275050}
    f=funding(result,125,[40,40,20],[0,0,0],[0,0,0],400,[350,750,25]);assert f['total']==pytest.approx(1400.05);assert f['gap']==pytest.approx(275.05);assert f['public']==350;assert f['remaining']==50
    f=funding(result,125,[40,40,20],[20,60,20],[50,0,0],400,[350,1000,100]);assert f['total']==pytest.approx(1350.05);assert f['unallocated']==0
    with pytest.raises(ValueError):funding(result,125,[40,40,20],[20,60,20],[51,0,0],400,[350,1000,100])
def test_reverse(mc):
    m,c=mc; req,r,ach=reverse(m,c,'S07',1,1000,0,None);assert ach==pytest.approx(1000);assert req>0
    assert reverse(m,c,'S07',3,1000,0,None) is None
@pytest.mark.parametrize('mode',MODES)
@pytest.mark.parametrize('page',['لوحة القيادة','المحاكاة القطاعية','التخطيط العكسي','المفاضلة بين القطاعات','حساسية سعر الصرف','التمويل','التقارير'])
def test_modes_pages(page,mode,monkeypatch):
    import sys,runpy
    from test_interface import StubUI
    ui=StubUI(page,{'سيناريو التحليل':mode})
    monkeypatch.setitem(sys.modules,'streamlit',ui)
    runpy.run_path(str(Path(__file__).with_name('streamlit_app.py')),run_name='__main__')
    assert not [m for m in ui.messages if m[0]=='error']
    assert ('IIPS_Project.json' in ui.downloads) == (page != 'لوحة القيادة')
@pytest.mark.parametrize('path',list((Path(__file__).parent/'Training_Projects').glob('*.json')))
def test_training_cases(path):
    raw,m,s=restore_project(path.read_bytes())
    before,after=configurations(m,s['sector_config'],s['policy_assumptions'],MODES[2]); assert before[1].equals(s['sector_config'])
    s['page_values']['global|scenario_mode']=MODES[2];_,_,restored=restore_project(dump_project(s,raw));assert restored['page_values']['global|scenario_mode']==MODES[2]
