"""IIPS v1.0 calculation engine. Core IO equations retain the v0.3 Excel logic."""
from pathlib import Path
import numpy as np
import pandas as pd
import openpyxl

DEFAULT_BOOK = Path(__file__).with_name("Iraq_Industrial_Policy_Simulation_Investment_Reconciled.xlsx")

def _read_matrix(ws, r1, r2, c1, c2):
    return np.array([[float(ws.cell(r,c).value or 0) for c in range(c1,c2+1)] for r in range(r1,r2+1)], dtype=float)

def load_model(path=DEFAULT_BOOK):
    wb=openpyxl.load_workbook(path,data_only=True,read_only=False)
    A=_read_matrix(wb['مصفوفة_A_للنموذج'],4,18,2,16)
    B=_read_matrix(wb['مزيج_الاستثمار'],4,18,2,16)
    if A.shape!=(15,15) or B.shape!=(15,15): raise ValueError('يجب أن تكون A وB بحجم 15×15')
    if np.any(A<0) or np.any(B<0): raise ValueError('المصفوفتان A وB يجب ألا تتضمنا قيماً سالبة')
    if np.max(np.abs(B.sum(axis=0)-1))>1e-6: raise ValueError('أعمدة مصفوفة B يجب أن يساوي مجموع كل منها 1')
    if max(abs(np.linalg.eigvals(A)))>=1: raise ValueError('مصفوفة A غير مستقرة: نصف القطر الطيفي يجب أن يكون أقل من 1')
    L=np.linalg.inv(np.eye(15)-A)
    ws=wb['معاملات_ومضاعفات']; codes=[str(ws.cell(r,1).value) for r in range(4,19)]; names=[str(ws.cell(r,2).value) for r in range(4,19)]
    va=np.array([float(ws.cell(r,4).value or 0) for r in range(4,19)])
    exp=np.array([float(ws.cell(r,7).value or 0) for r in range(4,19)])
    imp=np.array([float(ws.cell(r,9).value or 0) for r in range(4,19)])
    jobs=np.array([float(ws.cell(r,11).value or 0) for r in range(4,19)])
    inv=np.array([float(ws.cell(r,13).value or 0) for r in range(4,19)])
    basews=wb['الخط_الأساسي']; baseline=np.array([float(basews.cell(r,3).value or 0) for r in range(4,19)])
    b_codes=[str(wb['مزيج_الاستثمار'].cell(3,c).value) for c in range(2,17)]
    # Reference sector assumptions; user can replace these in the app.
    aw=wb['افتراضات_استرشادية']
    ownership=[]; utilization=[]; elec_int=[]; water_int=[]; imported=[]
    for r in range(4,19):
        ownership.append([float(aw.cell(r,c).value or 0) for c in (4,5,6)])
        utilization.append(float(aw.cell(r,7).value or .6))
        elec_int.append(float(aw.cell(r,8).value or 20)); water_int.append(float(aw.cell(r,9).value or 100))
        imported.append(float(aw.cell(r,10).value or 0))
    # Explicit initial calibration ranges: illustrative, sector-differentiated starting values, not Iraqi estimates.
    # These remain editable and are tagged as indicative in the UI.
    elasticity=pd.DataFrame({
      'رمز القطاع':codes,'القطاع':names,
      'مرونة الطلب السعري للصادرات':[-1.1,-0.7,-1.0,-1.3,-1.4,-1.0,-1.2,-1.0,-1.3,-1.2,-1.0,-0.6,-0.8,-0.9,-0.8],
      'مرونة دخل الطلب الخارجي':[1.2,0.8,1.0,1.1,1.3,1.1,1.2,1.0,1.3,1.2,0.9,0.5,0.7,0.9,0.8],
      'مرونة العرض التصديري':[0.8,0.4,0.7,0.9,1.0,0.7,0.8,0.8,1.0,0.9,0.8,0.3,0.5,0.6,0.5],
      'مرونة الطلب المحلي السعرية':[-0.5,-0.2,-0.6,-0.7,-0.9,-0.6,-0.5,-0.6,-0.8,-0.7,-0.6,-0.2,-0.5,-0.6,-0.4],
      'مرونة دخل الطلب المحلي':[0.9,0.4,0.8,1.0,1.1,0.9,1.0,0.9,1.1,1.0,0.9,0.5,0.8,0.9,0.8],
      'مرونة الطلب السعري للواردات':[-0.8,-0.4,-0.7,-0.9,-1.0,-0.8,-0.7,-0.8,-1.0,-0.9,-0.8,-0.3,-0.6,-0.7,-0.6],
      'مرونة دخل الواردات':[0.8,0.5,0.8,0.9,1.0,0.9,1.0,0.9,1.0,1.0,0.8,0.4,0.7,0.8,0.7],
      'تمرير سعر الصرف للواردات':[0.65,0.45,0.6,0.7,0.75,0.7,0.75,0.7,0.75,0.75,0.65,0.4,0.5,0.55,0.5],
      'مرونة إحلال الواردات':[0.5,0.2,0.4,0.7,0.6,0.5,0.4,0.5,0.6,0.6,0.5,0.2,0.3,0.4,0.3],
      'مرونة الاستثمار للعائد': [0.7,0.4,0.6,0.8,0.9,0.8,0.8,0.8,0.9,0.9,0.7,0.3,0.5,0.5,0.5],
      'مرونة الإنتاج للكهرباء':[0.25,0.15,0.25,0.3,0.35,0.3,0.25,0.35,0.3,0.3,0.35,0.1,0.1,0.1,0.1],
      'مرونة الإنتاج للوقود والغاز':[0.15,0.25,0.2,0.15,0.15,0.35,0.1,0.3,0.15,0.15,0.2,0.2,0.05,0.05,0.05],
      'مرونة الإنتاج للمياه':[0.25,0.05,0.15,0.3,0.2,0.3,0.1,0.2,0.1,0.1,0.2,0.15,0.05,0.05,0.05],
      'مرونة الإنتاج للعمالة':[0.35,0.1,0.25,0.45,0.5,0.2,0.3,0.2,0.25,0.2,0.2,0.1,0.25,0.3,0.3],
      'مرونة الإنتاج لرأس المال':[0.35,0.6,0.4,0.3,0.25,0.45,0.4,0.5,0.55,0.5,0.45,0.6,0.35,0.3,0.25],
      'معدل استغلال الطاقة':utilization,'كثافة الكهرباء MWh/مليون د.ع':elec_int,'كثافة المياه م3/مليون د.ع':water_int,
      'المحتوى المستورد':imported,'حصة الملكية العامة':np.array(ownership)[:,0], 'حصة الملكية الخاصة':np.array(ownership)[:,1], 'حصة الملكية المختلطة/الأجنبية':np.array(ownership)[:,2]
    })
    wb.close()
    return dict(codes=codes,names=names,A=A,B=B,L=L,va=va,export=exp,imports=imp,jobs=jobs,investment=inv,baseline=baseline,b_codes=b_codes,b_sums=B.sum(axis=0),elasticity=elasticity,source=Path(path).name)

def multipliers(m):
    L=m['L']; return pd.DataFrame({'رمز القطاع':m['codes'],'القطاع':m['names'],'مضاعف الإنتاج':L.sum(axis=0),'مضاعف القيمة المضافة':m['va']@L,'مضاعف الصادرات':m['export']@L,'مضاعف الواردات':m['imports']@L,'مضاعف العمالة':(m['jobs']/1000)@L,'مضاعف الاستثمار':m['investment']@L})

def investment_shock(m,code,amount,project='مشروع جديد'):
    idx=m['codes'].index(code); col=m['b_codes'].index(code); mix=m['B'][:,col].copy()
    if project=='تحديث مشروع قائم':
        c=m['codes'].index('S13'); rec=[m['codes'].index(x) for x in ('S09','S10','S15')]; shifted=mix[c]*.2; mix[c]-=shifted; mix[rec]+=shifted*np.array([.5,.3,.2])
    elif project=='إعادة تأهيل':
        # Rehabilitation shifts procurement toward maintenance/engineering and away from new construction.
        c=m['codes'].index('S13'); rec=[m['codes'].index(x) for x in ('S09','S10','S15')]; shifted=mix[c]*.35; mix[c]-=shifted; mix[rec]+=shifted*np.array([.35,.25,.40])
    elif project=='توسعة مشروع قائم':
        c=m['codes'].index('S13'); rec=[m['codes'].index(x) for x in ('S09','S10')]; shifted=mix[c]*.1; mix[c]-=shifted; mix[rec]+=shifted*np.array([.55,.45])
    mix=mix/mix.sum(); return amount*mix,idx

def simulate(m,code,shock_type,amount,project='مشروع جديد',constraints=None,params=None):
    constraints=constraints or {}; params=params if params is not None else m['elasticity']; idx=m['codes'].index(code); requested_amount=float(amount); amount=requested_amount
    if len(params)!=15 or params['رمز القطاع'].tolist()!=m['codes']: raise ValueError('جدول المرونات يجب أن يحتوي القطاعات الخمسة عشر وبالترتيب المعتمد')
    numeric=params.select_dtypes(include=[np.number]).to_numpy(float)
    if not np.all(np.isfinite(numeric)): raise ValueError('جدول المرونات يحتوي قيماً غير رقمية أو غير منتهية')
    if np.any(params['معدل استغلال الطاقة'].to_numpy(float)<=0) or np.any(params['معدل استغلال الطاقة'].to_numpy(float)>=1): raise ValueError('معدل استغلال الطاقة يجب أن يكون أكبر من صفر وأقل من 100%')
    if amount<0: raise ValueError('قيمة الصدمة لا يمكن أن تكون سالبة')
    primary=np.zeros(15)
    if shock_type=='زيادة الاستثمار':
        f,idx=investment_shock(m,code,amount,project); primary[idx]=amount
    elif shock_type=='زيادة الطلب النهائي':
        f=np.zeros(15); f[idx]=amount
    elif shock_type=='زيادة الإنتاج المباشر':
        f=np.zeros(15); f[idx]=amount/m['L'][idx,idx]
    else: raise ValueError('نوع الصدمة غير معروف')
    # Government cap applies to public share of initial investment.
    gov_share=float(constraints.get('حصة التمويل الحكومي %',30))/100
    cap=constraints.get('سقف الاستثمار الحكومي')
    if shock_type=='زيادة الاستثمار' and cap is not None and gov_share>0 and amount*gov_share>float(cap):
        amount=float(cap)/gov_share; f,idx=investment_shock(m,code,amount,project); primary[:]=0; primary[idx]=amount
    x0=m['L']@f
    # Sector-specific incremental output capacity from installed capacity and resource availability.
    util=np.clip(params['معدل استغلال الطاقة'].to_numpy(float),.05,.99)
    headroom=m['baseline']*(1/util-1)
    elec=float(constraints.get('توافر الكهرباء %',100))/100; fuel=float(constraints.get('توافر الوقود والغاز %',100))/100; water=float(constraints.get('توافر المياه %',100))/100; labor=float(constraints.get('توافر العمالة %',100))/100
    # Resource-specific production capacity factors using sector elasticities; not a uniform economy-wide haircut.
    e=params['مرونة الإنتاج للكهرباء'].to_numpy(float); g=params['مرونة الإنتاج للوقود والغاز'].to_numpy(float); w=params['مرونة الإنتاج للمياه'].to_numpy(float); le=params['مرونة الإنتاج للعمالة'].to_numpy(float)
    factors=np.clip(elec**e * fuel**g * water**w * labor**le,0,1)
    capacity=headroom*factors
    # incremental rationing fixed point, with monotone convergence and tolerance
    x=np.zeros(15); converged=False
    for _ in range(20000):
        nxt=np.minimum(capacity,np.maximum(f+m['A']@x,0))
        if np.max(np.abs(nxt-x))<1e-7: x=nxt; converged=True; break
        x=nxt
    if not converged: raise RuntimeError('لم يتقارب حل قيود الموارد؛ راجع A والقيود.')
    # Sector-specific comparative statics. Positive FX means IQD depreciation.
    fx=float(constraints.get('تغير سعر الصرف %',0))/100
    p=params.copy(); passm=p['تمرير سعر الصرف للواردات'].to_numpy(float)
    imp_el=p['مرونة الطلب السعري للواردات'].to_numpy(float)
    import_price_factor=np.maximum(0.01,1+fx*passm)
    import_volume_factor=np.maximum(0,1+imp_el*(import_price_factor-1))
    # Nominal IQD import value reflects both exchange-rate valuation and quantity response.
    imp_factor=import_price_factor*import_volume_factor
    ex_el=p['مرونة الطلب السعري للصادرات'].to_numpy(float); supply=p['مرونة العرض التصديري'].to_numpy(float)
    export_income=p['مرونة دخل الطلب الخارجي'].to_numpy(float)
    ext_growth=float(constraints.get('نمو الطلب الخارجي %',0))/100
    domestic_growth=float(constraints.get('نمو الدخل المحلي %',0))/100
    domestic_income=p['مرونة دخل الطلب المحلي'].to_numpy(float)
    # Depreciation improves export price competitiveness; appreciation reverses the effect.
    export_volume_factor=np.maximum(0,1+(-ex_el)*fx*0.5+supply*fx*0.25+export_income*ext_growth)
    exp_coeff=m['export']*export_volume_factor*(1+fx)
    imp_coeff=m['imports']*imp_factor
    # Income-driven demand shifts are translated into a sectoral final-demand shock.
    if domestic_growth:
        demand_weights=np.maximum(m['baseline'],0); demand_weights=demand_weights/demand_weights.sum()
        f=f+domestic_growth*domestic_income*demand_weights*max(float(m['baseline'].sum()),0)
    # import substitution response to local supply capacity: bounded by import coefficient and sector elasticity
    substitution=float(constraints.get('هدف إحلال الواردات %',0))/100
    sub_coeff=np.minimum(m['imports'],m['imports']*substitution*p['مرونة إحلال الواردات'].to_numpy(float))
    d_va=x*m['va']; d_exp=x*exp_coeff; d_imp=x*np.maximum(0,imp_coeff-sub_coeff)
    d_jobs=x/1000*m['jobs']; induced=x*m['investment']
    total_inv=primary+induced
    df=pd.DataFrame({'رمز القطاع':m['codes'],'القطاع':m['names'],'الصدمة النهائية':f,'الإنتاج غير المقيد':x0,'التغير في الإنتاج':x,'التغير في القيمة المضافة':d_va,'التغير في الصادرات':d_exp,'التغير في الواردات الوسيطة':d_imp,'التغير في العمالة':d_jobs,'الاستثمار الأولي':primary,'الاستثمار التابع':induced,'إجمالي الاستثمار':total_inv,'الطاقة الإضافية المطلوبة':x*params['كثافة الكهرباء MWh/مليون د.ع'].to_numpy(float),'المياه الإضافية المطلوبة':x*params['كثافة المياه م3/مليون د.ع'].to_numpy(float)})
    totals={c:float(df[c].sum()) for c in ['التغير في الإنتاج','التغير في القيمة المضافة','التغير في الصادرات','التغير في الواردات الوسيطة','التغير في العمالة','الاستثمار الأولي','الاستثمار التابع','إجمالي الاستثمار','الطاقة الإضافية المطلوبة','المياه الإضافية المطلوبة']}
    totals.update({'الصدمة المطلوبة':float(requested_amount),'الصدمة النهائية':float(f.sum()),'الإنتاج غير المقيد':float(x0.sum()),'الصدمة المنفذة':float(primary.sum()),'الاستثمار المنفذ':float(primary.sum()),'توافر الكهرباء %':elec*100,'توافر الوقود والغاز %':fuel*100,'توافر المياه %':water*100,'تغير سعر الصرف %':fx*100,'نمو الطلب الخارجي %':ext_growth*100,'نمو الدخل المحلي %':domestic_growth*100})
    return df,totals,{'القطاع':code,'نوع الصدمة':shock_type,'نوع المشروع':project,**constraints}

def simulate_project_mix(m,code,amount,project_mix,constraints=None,params=None):
    if not project_mix or abs(sum(project_mix.values())-100)>1e-6:
        raise ValueError('مجموع نسب توزيع الاستثمار يجب أن يساوي 100%.')
    parts=[]
    for project,share in project_mix.items():
        if share<0 or share>100: raise ValueError('نسب توزيع الاستثمار يجب أن تكون بين 0 و100%.')
        if share>0:
            parts.append(simulate(m,code,'زيادة الاستثمار',amount*share/100,project,constraints,params))
    if not parts: raise ValueError('يجب تخصيص الاستثمار لنوع مشروع واحد على الأقل.')
    df=parts[0][0].copy()
    for col in df.columns:
        if col not in ('رمز القطاع','القطاع'):
            df[col]=sum(part[0][col].to_numpy(float) for part in parts)
    totals={k:sum(part[1][k] for part in parts) for k in parts[0][1]}
    return df,totals,{'توزيع الاستثمار حسب نوع المشروع':dict(project_mix),**(constraints or {})}

def screen_all_sectors(m,amount,project='مشروع جديد',constraints=None,params=None,project_mix=None):
    rows=[]
    for code in m['codes']:
        if project_mix:
            df,t,controls=simulate_project_mix(m,code,amount,project_mix,constraints,params)
        else:
            df,t,controls=simulate(m,code,'زيادة الاستثمار',amount,project,constraints,params)
        rows.append({'رمز القطاع':code,'القطاع':m['names'][m['codes'].index(code)],**t})
    return pd.DataFrame(rows)

def weighted_ranking(screen,weights):
    if not weights or abs(sum(weights.values())-100)>1e-6: raise ValueError('مجموع الأوزان يجب أن يساوي 100%')
    mapping={'الإنتاج':'التغير في الإنتاج','القيمة المضافة':'التغير في القيمة المضافة','الصادرات':'التغير في الصادرات','العمالة':'التغير في العمالة','خفض الواردات':'التغير في الواردات الوسيطة','خفض كثافة الطاقة':'الطاقة الإضافية المطلوبة','خفض كثافة المياه':'المياه الإضافية المطلوبة'}
    score=np.zeros(len(screen)); used=[]
    for goal,w in weights.items():
        if goal not in mapping or w<=0: continue
        col=mapping[goal]; vals=screen[col].to_numpy(float)
        if goal.startswith('خفض '): norm=(vals.max()-vals)/(vals.max()-vals.min()) if vals.max()!=vals.min() else np.ones(len(vals))
        else: norm=(vals-vals.min())/(vals.max()-vals.min()) if vals.max()!=vals.min() else np.ones(len(vals))
        score+=w/100*norm; used.append(goal)
    out=screen[['رمز القطاع','القطاع']].copy(); out['الدرجة المركبة من 100']=score*100
    return out.sort_values('الدرجة المركبة من 100',ascending=False).reset_index(drop=True)
