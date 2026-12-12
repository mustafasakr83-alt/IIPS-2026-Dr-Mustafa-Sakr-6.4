"""Policy package utilities, independent from the original economic engine."""
import pandas as pd

INSTRUMENTS = {
'الكهرباء والطاقة':['تحديث الربط الكهربائي','حلول الطاقة الصناعية','تحسين كفاءة الطاقة'],
'الغاز والوقود':['تطوير إمدادات الغاز','تحسين كفاءة الوقود'],
'المياه':['إعادة استخدام المياه الصناعية','تحديث شبكات المياه'],
'التمويل':['قروض صناعية ميسرة','منح استثمار مماثلة'],
'المهارات':['تدريب مهني متخصص','تدريب العاملين داخل المنشآت'],
'التكنولوجيا':['تحديث المعدات وخطوط الإنتاج','برنامج نقل التكنولوجيا'],
'المواصفات والجودة':['دعم الاعتماد والمطابقة','تحديث مختبرات الفحص'],
'النفاذ إلى الأسواق':['تمويل الصادرات','الترويج التجاري','تحسين الخدمات اللوجستية'],
'المدخلات المستوردة':['تنمية الموردين المحليين','برنامج إحلال المدخلات المستوردة']}

def proposals(diagnosis, minimum=61):
    out=[]
    for issue,score in sorted(diagnosis.items(),key=lambda x:-x[1]):
        if score>=minimum:
            out.extend({'المشكلة':issue,'درجة الحدة':score,'الإجراء':name} for name in INSTRUMENTS.get(issue,[]))
    return pd.DataFrame(out,columns=['المشكلة','درجة الحدة','الإجراء'])

def totals(rows, sector=None):
    data=[r for r in rows if sector is None or r['sector']==sector]
    direct=sum(float(r['cost']) for r in data if r['kind']=='إنفاق مباشر')
    return {'direct':direct}

def validate_row(row):
    if not row.get('sector') or not row.get('instrument') or not row.get('constraint'):
        raise ValueError('Sector, instrument and constraint are required')
    if row.get('kind') != 'إنفاق مباشر':
        raise ValueError('Unknown commitment type')
    cost=float(row['cost'])
    if not 0 < cost < float('inf'):
        raise ValueError('Cost must be finite and positive')
    for key,limit in (("owner",500),("description",2000)):
        if key in row and (not isinstance(row[key],str) or len(row[key])>limit): raise ValueError("Invalid policy description")
    return True


def legacy_credit_row(row):
    return isinstance(row,dict) and (row.get('kind')=='ضمان ائتماني' or row.get('instrument')=='ضمانات ائتمانية')
