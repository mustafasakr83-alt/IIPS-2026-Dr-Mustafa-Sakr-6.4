import pytest
import numpy as np
from model2 import *
from sector_ui import *
@pytest.fixture(scope='module')
def mc():
    m=load_model(); return m,defaults(m)
@pytest.mark.parametrize('col',['electricity','gas','water','labor','government','new','foreign_intermediate','foreign_capital'])
@pytest.mark.parametrize('row',range(8))
def test_independent(mc,col,row):
    m,c=mc; idx=industrial_indices(m); d=c.iloc[idx][['code',col]].copy(); d.iloc[row,1]=0 if d.iloc[row,1]!=0 else 100; out=merge_sector_rows(m,c,d,[col]); assert np.flatnonzero(out[col].to_numpy()!=c[col].to_numpy()).tolist()==[idx[row]]
    if col in ['electricity','gas','water','labor']:
        assert matrices(m,out)[1][idx[row]]==0
        assert np.allclose(np.delete(matrices(m,out)[1],idx[row]),np.delete(matrices(m,c)[1],idx[row]))
    if col=='new': assert not np.allclose(matrices(m,out)[0][:,idx[row]],matrices(m,c)[0][:,idx[row]])
@pytest.mark.parametrize('value',[-1,101,float('nan')])
def test_invalid(mc,value):
    m,c=mc; d=c.iloc[industrial_indices(m)][['code','gas']].copy(); d.iloc[0,1]=value
    with pytest.raises(ValueError): merge_sector_rows(m,c,d,['gas'])
def test_wrong_order(mc):
    m,c=mc; d=c.iloc[industrial_indices(m)][['code','gas']].iloc[::-1]
    with pytest.raises(ValueError): merge_sector_rows(m,c,d,['gas'])
def test_zero_resource_joint(mc):
    m,c=mc; c.loc[3,'gas']=0; r=run(m,c,np.eye(15)[3]*100000); assert r['x'][3]==0
