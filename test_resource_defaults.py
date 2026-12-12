import numpy as np
from model2 import defaults,load_model,matrices,run
from resource_defaults import RESOURCE_FIELDS, replace_unconstrained_rows

def test_defaults():
    m=load_model(); c=defaults(m); a=c[list(RESOURCE_FIELDS)].to_numpy()
    assert a.shape==(15,4) and np.all((a>0)&(a<100))
    assert len(set(map(tuple,a)))==15
    assert c.loc[c.code=='S04','water'].iloc[0]==45
    assert c.loc[c.code=='S06','gas'].iloc[0]==35
    assert c.loc[c.code=='S09','labor'].iloc[0]==40
    full=c.copy(); full[list(RESOURCE_FIELDS)]=100.
    assert np.all(matrices(m,c)[1]<matrices(m,full)[1])
    for i in range(15):
        r=run(m,c,np.eye(15)[i]*1e8)
        assert np.all(r['x']<=matrices(m,c)[1]+1e-6)

def test_migration():
    m=load_model(); c=defaults(m); c[list(RESOURCE_FIELDS)]=100.
    c.loc[3,'water']=42; c.loc[4,'government']=17
    original=c.copy(); out=replace_unconstrained_rows(c)
    assert original.equals(c)
    assert out.loc[3].equals(c.loc[3])
    assert out.loc[4,'government']==17 and out.loc[4,'water']==65
    assert out.loc[5,'gas']==35
