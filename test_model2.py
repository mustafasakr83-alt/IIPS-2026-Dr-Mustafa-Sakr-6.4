from model2 import *
import pytest
@pytest.fixture(scope='module')
def mc():
    m=load_model(); return m,defaults(m)
def test_zero(mc):
    m,c=mc; assert np.allclose(run(m,c,np.zeros(15))['effects'],0)
def test_mix(mc):
    m,c=mc; a=np.eye(15)[3]*10000; c=c.copy(); c.new=100; x=run(m,c,a)['x']; c.new=0; y=run(m,c,a)['x']; assert not np.allclose(x,y)
def test_joint(mc):
    m,c=mc; r=run(m,c,np.ones(15)*1e9,govcap=10000); assert r['public']<=10000.001; assert np.all(r['x']<=matrices(m,c)[1]+1e-5)
def test_fx(mc):
    m,c=mc; a=np.eye(15)[3]*10000; assert not np.allclose(run(m,c,a,fx=10)['effects'],run(m,c,a)['effects'])
def test_plan(mc):
    m,c=mc; idx=np.arange(5); a,ok=plan(m,c,idx,baseline(m)*.2,np.ones(5)/5,0,100000,1e6,np.ones(5)/5); assert a.sum()<=1e6; assert np.allclose(a,a.mean()); assert a.sum()*.3<=100000.01
@pytest.mark.parametrize('scores',[[1,2,3,4,5],[-1,-2,-3,-4,-5],[0,0,1,0,0]])
def test_methods(scores):
    d=allocation_methods(scores,[.1,.2,.3,.2,.2]); assert len(d)==3
    for s in d.values(): assert np.isclose(s.sum(),1) and np.all(s>=0)
@pytest.mark.parametrize('budget',[0,10000,1e7,1e10])
@pytest.mark.parametrize('shares',[[.2]*5,[.1,.2,.3,.2,.2],[1,0,0,0,0]])
def test_budget(mc,budget,shares):
    m,c=mc; r=fixed_budget_plan(m,c,np.arange(3,8),shares,budget,govcap=100000)
    assert r['total_investment']<=budget+1e-5 and r['public']<=100000+1e-5
    assert np.isclose(r['primary']+r['complementary'],r['total_investment'])
    if r['primary']>0: assert np.allclose(r['allocation'][3:8]/r['primary'],shares)
def test_bad_shares():
    with pytest.raises(ValueError): allocation_methods([1]*5,[.1]*5)
def test_import_cap(mc):
    m,c=mc; r=run(m,c,np.ones(15)*1e15,SHOCKS[3]); assert np.all(r['allocation']<=m['imports']*m['baseline']+1e-6)

@pytest.mark.parametrize('shares',[[.2]*5,[.1,.2,.3,.2,.2],[1,0,0,0,0]])
def test_target_unreachable_imports(mc,shares):
    m,c=mc; r=target_plan(m,c,np.arange(3,8),shares,np.ones(5)*100)
    assert not r['feasible'] and np.isinf(r['required_by_goal'][3])
    assert r['remaining'][3]>=100 and np.isfinite(r['total_investment'])
@pytest.mark.parametrize('shares',[[.2]*5,[.1,.2,.3,.2,.2],[1,0,0,0,0]])
def test_target_feasible(mc,shares):
    m,c=mc; m=m.copy(); m['imports']=np.zeros(15); idx=np.arange(3,8); a=np.zeros(15); a[idx]=np.array(shares)*1000
    ref=run(m,c,a); gap=SIGN*ref['effects']; r=target_plan(m,c,idx,shares,gap)
    assert r['feasible'] and np.isclose(r['total_investment'],ref['total_investment']) and np.allclose(r['remaining'],0,atol=1e-6)
def test_target_cap(mc):
    m,c=mc; r=target_plan(m,c,np.arange(3,8),[.2]*5,np.ones(5)*1e9,govcap=100)
    assert not r['feasible'] and r['public']<=100.00001
    assert np.all(r['x']<=matrices(m,c)[1]+1e-6)
def test_target_invalid(mc):
    m,c=mc
    with pytest.raises(ValueError): target_plan(m,c,np.arange(5),[.1]*5,np.ones(5))
