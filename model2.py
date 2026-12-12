import numpy as np
import pandas as pd
from scipy.optimize import linprog
from engine import load_model, investment_shock
from resource_defaults import RESOURCE_BASELINE, RESOURCE_FIELDS
GOALS=['الإنتاج','القيمة المضافة','الصادرات','الواردات','العمالة']
SHOCKS=['زيادة الاستثمار','زيادة الإنتاج المباشر','زيادة الصادرات','إحلال الواردات','زيادة الطلب النهائي']
SIGN=np.array([1,1,1,-1,1])
def baseline(m):
    return np.array([m['baseline'].sum(),m['va']@m['baseline'],m['export']@m['baseline'],m['imports']@m['baseline'],m['jobs']@m['baseline']/1000])
def defaults(m):
    resources = np.asarray([RESOURCE_BASELINE[code] for code in m['codes']], dtype=float)
    return pd.DataFrame({'code':m['codes'],**{k:resources[:,j] for j,k in enumerate(RESOURCE_FIELDS)},'government':30.,'new':50.,'foreign_intermediate':m['elasticity']['المحتوى المستورد'].to_numpy()*100,'foreign_capital':m['elasticity']['المحتوى المستورد'].to_numpy()*100})
def validate(m,c):
    if c.code.tolist()!=m['codes'] or not np.isfinite(c.iloc[:,1:].to_numpy(float)).all() or ((c.iloc[:,1:]<0)|(c.iloc[:,1:]>100)).any().any(): raise ValueError('Invalid sector percentages / نسب قطاعية غير صالحة')
def matrices(m,c,fx=0):
    validate(m,c); p=m['elasticity']; fx=float(fx)/100
    if fx<=-1: raise ValueError('FX must exceed -100%')
    passm=p['تمرير سعر الصرف للواردات'].to_numpy(float); cost=fx*passm*c.foreign_intermediate.to_numpy()/100
    ex=np.maximum(0,1+p['مرونة الطلب السعري للصادرات'].to_numpy()*(cost-fx)); im=np.maximum(0,1+p['مرونة الطلب السعري للواردات'].to_numpy()*fx*passm)
    B=np.column_stack([(investment_shock(m,k,1,'مشروع جديد')[0]*c.new.iloc[i]+investment_shock(m,k,1,'إعادة تأهيل')[0]*(100-c.new.iloc[i]))/100 for i,k in enumerate(m['codes'])]); B=B/np.maximum(.01,1+fx*passm*c.foreign_capital.to_numpy()/100)
    util=p['معدل استغلال الطاقة'].to_numpy(float); assert np.all(np.isfinite(util)) and np.all((util>0)&(util<1)); cap=m['baseline']*(1/util-1)*np.min(c[['electricity','gas','water','labor']].to_numpy()/100,axis=1)
    Q=np.vstack([np.ones(15),m['va'],m['export']*ex,m['imports']*im,m['jobs']/1000]); return B,cap,Q

def run(m,c,amounts,shock=SHOCKS[0],fx=0,govcap=None):
    B,cap,Q=matrices(m,c,fx); a=np.asarray(amounts,float); assert a.shape==(15,) and np.all(np.isfinite(a)) and np.all(a>=0)
    requested=a.copy()
    if shock==SHOCKS[3]: a=np.minimum(a,m['imports']*m['baseline'])
    D=B if shock==SHOCKS[0] else np.diag(1/np.diag(m['L'])) if shock==SHOCKS[1] else np.eye(15)
    X=m['L']@D; x=X@a; scale=min(1.,np.min(np.divide(cap,x,out=np.full(15,np.inf),where=x>0)))
    gov=c.government.to_numpy()/100; public=gov@a if shock==SHOCKS[0] else 0
    if govcap is not None and public>0: scale=min(scale,govcap/public)
    a=a*scale; x=x*scale; effects=Q@x
    if shock==SHOCKS[2]: effects[2]=a.sum() # direct export demand, not counted twice
    if shock==SHOCKS[3]: effects[3]-=a.sum()
    primary=a.sum() if shock==SHOCKS[0] else 0.
    complementary=float(m['investment']@x)
    return dict(effects=effects,x=x,allocation=a,scale=float(a.sum()/requested.sum()) if requested.sum() else 1.,public=public*scale,private=primary-public*scale,primary=primary,complementary=complementary,total_investment=primary+complementary)
def compare(m,c,amount,shock,fx,govcap):
    return np.array([run(m,c,np.eye(15)[i]*amount,shock,fx,govcap)['effects'] for i in range(15)])
def contributions(e,gap): return np.divide(np.asarray(e)*SIGN,gap,out=np.zeros_like(np.asarray(e),dtype=float),where=np.asarray(gap)>0)*100

def plan(m,c,idx,gap,w,fx,govcap,budget=None,shares=None):
    B,cap,Q=matrices(m,c,fx); X=(m['L']@B)[:,idx]; H=SIGN[:,None]*(Q@X); g=c.government.to_numpy()[idx]/100; n=len(idx)
    A=np.vstack([X,g]); b=np.r_[cap,govcap if govcap is not None else 1e30]; eq=None; beq=None
    if shares is not None:
        s=np.asarray(shares); eq=np.eye(n)-s[:,None]; beq=np.zeros(n)
    if budget is not None: A=np.vstack([A,np.ones(n)]); b=np.r_[b,budget]
    else:
        r=linprog(np.ones(n),A_ub=np.vstack([A,-H]),b_ub=np.r_[b,-gap],A_eq=eq,b_eq=beq,bounds=(0,None),method='highs')
        if r.success: return r.x,True
    # best weighted capped attainment, including explicit shortfalls
    AA=np.block([[A,np.zeros((len(b),5))],[-H,np.eye(5)]]); bb=np.r_[b,np.zeros(5)]; E=None if eq is None else np.c_[eq,np.zeros((n,5))]
    r=linprog(np.r_[np.zeros(n),-w/np.maximum(gap,1)],A_ub=AA,b_ub=bb,A_eq=E,b_eq=beq,bounds=[(0,None)]*n+[(None,float(z)) for z in gap],method='highs')
    return (r.x[:n] if r.success else np.zeros(n)),False


def allocation_methods(scores, custom):
    scores=np.asarray(scores,float); custom=np.asarray(custom,float)
    if scores.shape!=(5,) or not np.isfinite(scores).all(): raise ValueError('Five finite scores required')
    if custom.shape!=(5,) or not np.isfinite(custom).all() or np.any(custom<0) or not np.isclose(custom.sum(),1): raise ValueError('Shares must total 100%')
    positive=np.maximum(scores,0); equal=np.ones(5)/5
    return {'Equal':equal,'Proportional':positive/positive.sum() if positive.sum()>0 else equal.copy(),'Custom':custom}

def fixed_budget_plan(m,c,idx,shares,budget,fx=0,govcap=None):
    full=np.zeros(15); full[idx]=np.asarray(shares)*budget
    r=run(m,c,full,fx=fx,govcap=govcap)
    # Budget covers primary and complementary investment, with common scaling preserving shares.
    if r['total_investment']>budget and budget>=0:
        r=run(m,c,r['allocation']*budget/r['total_investment'],fx=fx,govcap=govcap)
    return r


def target_plan(m,c,idx,shares,gap,fx=0,govcap=None):
    """Minimum primary investment at fixed shares; all effects are linear until shared caps bind."""
    idx=np.asarray(idx,int); s=np.asarray(shares,float); gap=np.asarray(gap,float)
    if s.shape!=(len(idx),) or np.any(s<0) or not np.isfinite(s).all() or not np.isclose(s.sum(),1): raise ValueError('Invalid shares')
    if gap.shape!=(5,) or not np.isfinite(gap).all() or np.any(gap<0): raise ValueError('Invalid gaps')
    B,cap,Q=matrices(m,c,fx); direction=np.zeros(15); direction[idx]=s
    x=m['L']@B@direction; h=SIGN*(Q@x)
    required=np.divide(gap,h,out=np.full(5,np.inf),where=h>0); required[gap==0]=0
    ceiling=float(np.min(np.divide(cap,x,out=np.full(15,np.inf),where=x>0)))
    public=float(c.government.to_numpy()@direction/100)
    if govcap is not None and public>0: ceiling=min(ceiling,govcap/public)
    need=float(required.max()); feasible=bool(np.isfinite(need) and need<=ceiling+1e-7 and not (need>0 and np.any((gap==0)&(h<0))))
    # If infeasible, show maximum feasible scale, not a fictitious required budget.
    amount=min(need,ceiling) if np.isfinite(need) else ceiling
    if not np.isfinite(amount): amount=0.
    r=run(m,c,direction*max(0,amount),fx=fx,govcap=govcap)
    factor=1+float(m['investment']@x)
    r.update(feasible=feasible,required_by_goal=required*factor,theoretical_total=need*factor,maximum_total=ceiling*factor,remaining=np.maximum(0,gap-SIGN*r['effects']))
    return r
