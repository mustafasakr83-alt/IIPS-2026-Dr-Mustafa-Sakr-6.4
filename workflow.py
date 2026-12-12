"""Navigation and display helpers only: the economic model is unchanged."""
import pandas as pd
import numpy as np
MENU=['لوحة القيادة','الأهداف الوطنية','تشخيص القطاعات','إعدادات المحاكاة','تصميم حزمة السياسات','أثر حزمة السياسات','المحاكاة القطاعية','التخطيط العكسي','المفاضلة بين القطاعات','حساسية سعر الصرف','التمويل','التقارير','تحديث قاعدة البيانات','إدارة المشروعات']
SETTINGS=MENU[1:4]
PAGE_LABELS=dict(zip(MENU,['الصفحة الرئيسية | الغلاف','الأهداف الوطنية','تشخيص المشكلات','قيود الموارد','02 | توصيف السياسات','03 | أثر السياسات','04 | أثر الاستثمار قبل وبعد السياسة','05 | التخطيط العكسي','06 | المفاضلة بين الصناعات','07 | حساسية سعر الصرف','08 | التمويل المتكامل','09 | التقارير النهائية','تحديث قاعدة البيانات','إدارة المشروعات']))
TIME_SCOPE='أثر ساكن على مستوى النشاط؛ ليس مجموع الفترة ولا تدفقاً سنوياً متكرراً مثبتاً'
TIME_NOTE='الدلالة الزمنية: نموذج ساكن؛ الإنتاج والقيمة المضافة والتجارة تغيرات في مستوى النشاط، والوظائف عدد وظائف. سنوات الأساس والهدف أفق للمستهدفات لا جدول تشغيل. الاستثمار وتكلفة الحزمة مبالغ غير موزعة زمنياً؛ لا تضرب الأثر في عدد السنوات.'
SHARED_PAGES=['أثر حزمة السياسات','المحاكاة القطاعية','تصميم حزمة السياسات','التمويل','التقارير','التخطيط العكسي','تشخيص القطاعات']
SECTORS=['impact_sector','sim','policy_sector','finance_investment','report_sector','reverse','diagnosis']
AMOUNTS=['impact_amount','الصدمة الاستثمارية (مليون د.ع)','design_amount','finance_amount','report_amount']
FX=['impact_fx','تغير تكلفة العملة الأجنبية %','design_fx','finance_fx','report_fx']
# Legacy keys remain readable; impact page wins if old pages had different inputs.
LEGACY={
'global|case_sector':[f'{p}|{k}' for p,k in zip(SHARED_PAGES,SECTORS)],
'global|case_amount':[f'{p}|{k}' for p,k in zip(SHARED_PAGES,AMOUNTS)],
'global|case_fx':[f'{p}|{k}' for p,k in zip(SHARED_PAGES,FX)]}
def shared_token(page,token):
    if page not in SHARED_PAGES: return token
    key=token.split('|',1)[1]
    if key in SECTORS: return 'global|case_sector'
    if key in AMOUNTS: return 'global|case_amount'
    if key in FX or (page=='التخطيط العكسي' and key=='تغير تكلفة العملة الأجنبية %'): return 'global|case_fx'
    return token

def legacy_value(stored,token,local):
    for key in LEGACY.get(token,[local]):
        if key in stored: return stored[key]
    return stored.get(local)

def comparison_table(before,after):
    names=['الإنتاج','القيمة المضافة','الصادرات','الواردات','الوظائف الإضافية','الاستثمار الأولي الممكن','الاستثمار التابع','إجمالي الاستثمار','نسبة تنفيذ الاستثمار']
    units=['مليار دينار']*4+['وظيفة']+['مليار دينار']*3+['%']
    def row(r): return np.r_[r['effects'][:4]/1000,r['effects'][4],r['primary']/1000,r['complementary']/1000,r['total_investment']/1000,r['scale']*100]
    a,b=row(before),row(after)
    return pd.DataFrame([a,b,b-a],columns=[f'{n} ({u})' for n,u in zip(names,units)]).assign(السيناريو=['قبل السياسة','بعد السياسة','الفرق بعد - قبل'])[['السيناريو',*[f'{n} ({u})' for n,u in zip(names,units)]]]

def binding_constraints(m,c,code,amount,fx,govcap):
    """Identify limiting factors using the exact investment scaling equations in model2.run."""
    from model2 import matrices
    B,cap,_=matrices(m,c,fx)
    i=m['codes'].index(code)
    x=(m['L']@B[:,i])*amount
    ratios=np.divide(cap,x,out=np.full(len(x),np.inf),where=x>0)
    public=float(c.government.iloc[i])*amount/100
    financial=govcap/public if govcap is not None and public>0 else np.inf
    scale=min(1.,float(ratios.min()),financial)
    labels=[]
    if scale>=1-1e-9: labels.append('لا قيد يخفض حجم الاستثمار المطلوب')
    else:
        if np.isclose(financial,scale,rtol=1e-8,atol=1e-10): labels.append('السقف الحكومي للاستثمار الأولي')
        for j in np.where(np.isclose(ratios,scale,rtol=1e-8,atol=1e-10))[0]:
            labels.append('الطاقة الإضافية / الموارد: '+m['names'][j])
    return '؛ '.join(labels),scale


def normalize_case_inputs(state):
    """One authoritative case amount; legacy per-page values are only fallback."""
    v=state['page_values']
    for token, fallback in [('global|case_amount',state['shock']),('global|case_sector','S07'),('global|case_fx',0)]:
        if token not in v:
            old=legacy_value(v,token,'unused')
            v[token]=fallback if old is None else old
    state['shock']=float(v['global|case_amount'])
    return state
