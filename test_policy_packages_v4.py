from policy_packages_v4 import proposals,totals,validate_row

def test_proposals():
    d=proposals({'التمويل':85,'المياه':40})
    assert len(d)==2 and set(d['المشكلة'])=={'التمويل'}

def test_totals():
    a=[dict(sector='S04',constraint='التمويل',instrument='قروض',cost=25,kind='إنفاق مباشر'),dict(sector='S04',constraint='التمويل',instrument='ضمانات',cost=100,kind='ضمان ائتماني')]
    assert totals(a)=={'direct':25}
    assert validate_row(a[0])
