import numpy as np
import pytest
from model2 import load_model, defaults
from scenario import valid_weights, apply_assumptions, before_after
from report_export import pdf_report

@pytest.fixture(scope='module')
def mc():
    m=load_model();return m,defaults(m)

def test_weights():
    assert valid_weights([20]*5)
    assert not valid_weights([20]*4+[10])
    assert not valid_weights([30,30,30,20,-10])
    assert not valid_weights([20,20,20,20,np.nan])

def test_no_mutation_and_identity(mc):
    m,c=mc; original=c.copy(); a,b=before_after(m,c,[],'S07',100000)
    assert np.allclose(a['effects'],b['effects']); assert c.equals(original)

def test_resource_effect(mc):
    m,c=mc; a,b=before_after(m,c,[{'sector':'S07','field':'electricity','value':0}],'S07',100000)
    assert a['effects'][0]>0 and b['effects'][0]==0
    assert c.loc[c.code=='S07','electricity'].iloc[0]==defaults(m).loc[c.code=='S07','electricity'].iloc[0]

@pytest.mark.parametrize('value',[-1,101,np.nan])
def test_invalid_assumption(mc,value):
    m,c=mc
    with pytest.raises(ValueError):apply_assumptions(m,c,[{'sector':'S07','field':'electricity','value':value}])

def test_pdf():
    data=pdf_report('الصناعات الدوائية',2024,2030,1000,{'القيمة المضافة':100},[],0)
    assert data.startswith(b'%PDF') and len(data)>1000


def test_pdf_comparison(mc):
    from workflow import comparison_table
    m,c=mc
    a,b=before_after(m,c,[],'S07',100000)
    data=pdf_report('الصناعات الدوائية',2024,2030,100000,comparison_table(a,b),[],0)
    assert data.startswith(b'%PDF') and len(data)>1000
