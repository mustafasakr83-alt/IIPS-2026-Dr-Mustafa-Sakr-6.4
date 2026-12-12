import numpy as np
from engine import load_model, simulate, multipliers, screen_all_sectors, weighted_ranking

M=load_model()

def test_matrix_integrity():
    assert M['A'].shape==(15,15) and M['B'].shape==(15,15) and M['L'].shape==(15,15)
    assert np.max(np.abs(M['B'].sum(axis=0)-1))<1e-8
    assert np.max(np.abs((np.eye(15)-M['A'])@M['L']-np.eye(15)))<1e-8
    assert np.all(np.isfinite(M['L']))

def test_excel_reference_reproduction():
    d,t,c=simulate(M,'S04','زيادة الاستثمار',100000,'مشروع جديد',{'حصة التمويل الحكومي %':100,'توافر الكهرباء %':100,'توافر الوقود والغاز %':100,'توافر المياه %':100,'توافر العمالة %':100,'تغير سعر الصرف %':0})
    expected={'التغير في الإنتاج':134367.73378467566,'التغير في القيمة المضافة':74187.0236659412,'التغير في الصادرات':22939.679531780974,'التغير في الواردات الوسيطة':25812.97633389807,'الاستثمار التابع':27793.75393197538}
    for k,v in expected.items(): assert abs(t[k]-v)<1e-5,(k,t[k],v)

def test_screen_and_ranking():
    s=screen_all_sectors(M,1000)
    assert len(s)==15 and s['رمز القطاع'].nunique()==15
    r=weighted_ranking(s,{'الإنتاج':25,'القيمة المضافة':25,'الصادرات':20,'العمالة':20,'خفض الواردات':10})
    assert len(r)==15 and r['الدرجة المركبة من 100'].between(0,100).all()

def test_constraints_monotonic_and_fx():
    _,base,_=simulate(M,'S04','زيادة الاستثمار',10000)
    _,tight,_=simulate(M,'S04','زيادة الاستثمار',10000,constraints={'توافر الكهرباء %':60,'توافر الوقود والغاز %':60,'توافر المياه %':60,'توافر العمالة %':100})
    assert tight['التغير في الإنتاج']<=base['التغير في الإنتاج']+1e-7
    _,fx0,_=simulate(M,'S04','زيادة الاستثمار',10000,constraints={'تغير سعر الصرف %':0})
    _,fx10,_=simulate(M,'S04','زيادة الاستثمار',10000,constraints={'تغير سعر الصرف %':10})
    assert np.isfinite(fx10['التغير في الصادرات']) and np.isfinite(fx10['التغير في الواردات الوسيطة'])
    assert abs(fx10['التغير في الصادرات']-fx0['التغير في الصادرات'])>0

def test_project_types_and_cap():
    for p in ['مشروع جديد','تحديث مشروع قائم','إعادة تأهيل','توسعة مشروع قائم']:
        _,t,_=simulate(M,'S04','زيادة الاستثمار',1000,p)
        assert abs(t['الاستثمار الأولي']-1000)<1e-6
    _,t,_=simulate(M,'S04','زيادة الاستثمار',10000,constraints={'حصة التمويل الحكومي %':100,'سقف الاستثمار الحكومي':2500})
    assert abs(t['الاستثمار الأولي']-2500)<1e-6

def test_fx_direction_and_parameter_validation():
    _,depr,_=simulate(M,'S04','زيادة الاستثمار',10000,constraints={'تغير سعر الصرف %':10})
    _,appr,_=simulate(M,'S04','زيادة الاستثمار',10000,constraints={'تغير سعر الصرف %':-10})
    assert depr['التغير في الصادرات']>appr['التغير في الصادرات']
    bad=M['elasticity'].copy(); bad.loc[0,'معدل استغلال الطاقة']=1.0
    try:
        simulate(M,'S04','زيادة الاستثمار',1000,params=bad)
        assert False,'Expected parameter validation error'
    except ValueError: pass

def test_missing_or_invalid_inputs():
    try:
        simulate(M,'S04','زيادة الاستثمار',-1)
        assert False,'Expected negative shock rejection'
    except ValueError: pass
    try:
        weighted_ranking(screen_all_sectors(M,1000),{'الإنتاج':60,'الصادرات':30})
        assert False,'Expected weight sum validation'
    except ValueError: pass

def test_direct_output_shock_is_nonnegative_and_targets_sector():
    d,t,_=simulate(M,'S04','زيادة الإنتاج المباشر',1000)
    assert (d['الصدمة النهائية']>=-1e-10).all()
    row=d.loc[d['رمز القطاع']=='S04'].iloc[0]
    assert abs(row['التغير في الإنتاج']-1000)<1e-7

def test_mixed_project_allocation_single_sector_and_all_sectors():
    from engine import simulate_project_mix
    mix={'مشروع جديد':40,'تحديث مشروع قائم':30,'إعادة تأهيل':20,'توسعة مشروع قائم':10}
    d,t,c=simulate_project_mix(M,'S04',1000,mix)
    assert abs(t['الاستثمار الأولي']-1000)<1e-6
    assert c['توزيع الاستثمار حسب نوع المشروع']==mix
    s=screen_all_sectors(M,1000,project_mix=mix)
    assert len(s)==15 and np.allclose(s['الاستثمار الأولي'],1000)

def test_mixed_project_allocation_rejects_bad_weights():
    from engine import simulate_project_mix
    try:
        simulate_project_mix(M,'S04',1000,{'مشروع جديد':60,'تحديث مشروع قائم':30})
        assert False,'Expected allocation sum validation'
    except ValueError: pass
