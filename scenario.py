"""Explicit user-entered counterfactual assumptions; no inferred cost-effect relation."""
import numpy as np
from model2 import validate, run, SIGN
FIELDS={'electricity':'توافر الكهرباء','gas':'توافر الغاز والوقود','water':'توافر المياه','labor':'توافر العمالة','government':'حصة التمويل الحكومي','new':'حصة المشروعات الجديدة','foreign_intermediate':'المحتوى المستورد للمدخلات','foreign_capital':'المحتوى المستورد للمعدات'}

def valid_weights(w):
    w=np.asarray(w,float)
    return w.shape==(5,) and np.isfinite(w).all() and (w>=0).all() and np.isclose(w.sum(),100)

def apply_assumptions(m,c,changes):
    out=c.copy(deep=True)
    for change in changes:
        code,field,value=change['sector'],change['field'],float(change['value'])
        if code not in m['codes'] or field not in FIELDS or not np.isfinite(value) or not 0<=value<=100:
            raise ValueError('افتراض قطاعي غير صالح')
        out.loc[out.code==code,field]=value
    validate(m,out)
    return out

def before_after(m,c,changes,code,amount,fx=0,govcap=None):
    a=np.zeros(len(m['codes']));a[m['codes'].index(code)]=amount
    before=run(m,c,a,fx=fx,govcap=govcap)
    after=run(m,apply_assumptions(m,c,changes),a,fx=fx,govcap=govcap)
    return before,after
