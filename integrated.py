"""Scenario and funding reconciliation, monetary values in billion IQD unless specified."""
import numpy as np
import pandas as pd
from scenario import FIELDS, apply_assumptions
from model2 import run, matrices, SIGN
MODES=['قبل السياسة','بعد السياسة','مقارنة السيناريوهين']
def configurations(m,c,assumptions,mode):
    changes=[dict(sector=k,field=f,value=v) for k,fs in assumptions.items() for f,v in fs.items()]
    after=apply_assumptions(m,c,changes)
    return [(MODES[0],c),(MODES[1],after)] if mode==MODES[2] else [(mode,after if mode==MODES[1] else c)]
def resource_table(c,code,assumptions):
    row=c.loc[c.code==code].iloc[0]; a=assumptions.get(code,{})
    return pd.DataFrame([{'السيناريو':'قبل السياسة',**{label:float(row[f]) for f,label in FIELDS.items()}},{'السيناريو':'بعد السياسة',**{label:float(a.get(f,row[f])) for f,label in FIELDS.items()}},{'السيناريو':'الفرق (نقطة مئوية)',**{label:float(a.get(f,row[f]))-float(row[f]) for f,label in FIELDS.items()}}])
def reverse(m,c,code,j,desired,fx,cap):
    i=m['codes'].index(code); B,_,Q=matrices(m,c,fx); u=(Q@m['L']@B)[j,i]*SIGN[j]
    if u<=0:return None
    required=desired/u; result=run(m,c,np.eye(len(m['codes']))[i]*required,fx=fx,govcap=cap)
    return required,result,float(result['effects'][j]*SIGN[j])
def funding(result,direct,policy_pct,dependent_pct,overlap_pct,cap,confirmed):
    # Overlap is same-source spending already included in primary/dependent investment.
    p=np.asarray(policy_pct,float)/100; d=np.asarray(dependent_pct,float)/100; o=np.asarray(overlap_pct,float)
    if not np.isfinite(np.r_[p,d,o,direct]).all() or direct<0 or (p<0).any() or (d<0).any() or not np.isclose(p.sum(),1) or d.sum()>1+1e-9 or (o<0).any():raise ValueError('تحقق من النسب والقيم؛ مجموع تمويل السياسة 100% والتابع لا يتجاوز 100%.')
    primary=np.array([result['public'],result['private'],0.])/1000; dependent=result['complementary']/1000; allocated=primary+dependent*d; policy=direct*p
    if (o>np.minimum(allocated,policy)+1e-8).any():raise ValueError('التداخل لكل مصدر لا يتجاوز التمويل الاستثماري وتكلفة السياسة لذلك المصدر.')
    net=allocated+policy-o; unallocated=max(0.,dependent*(1-d.sum())); total=float(net.sum()+unallocated)
    confirmed=np.asarray(confirmed,float)
    if not np.isfinite(confirmed).all() or (confirmed<0).any():raise ValueError('التمويل المؤكد غير صالح')
    # Funding gap is source-specific; excess in one source does not automatically fund another.
    gaps=np.maximum(0,net-confirmed); public=net[0]
    return dict(primary=primary,dependent=dependent*d,policy=policy,overlap=o,net=net,unallocated=unallocated,total=total,public=public,remaining=None if cap is None else cap-public,gaps=gaps,gap=float(gaps.sum()+unallocated))
