import pytest
from training_cases import CASES,load_case
from scenario import before_after
@pytest.mark.parametrize('label',list(CASES))
def test_training_case(label):
    raw,m,s=load_case(label)
    v=s['page_values']; code=v['global|case_sector']; amount=v['global|case_amount']
    changes=[dict(sector=k,field=f,value=x) for k,items in s['policy_assumptions'].items() for f,x in items.items()]
    b,a=before_after(m,s['sector_config'],changes,code,amount,v['global|case_fx'],s['govcap'])
    if 'الحل المتكامل' in label or ('القطاعات المرتبطة' in label and 'بداية التمرين' not in label):
        assert a['effects'][1]>b['effects'][1] and a['effects'][4]>b['effects'][4] and a['scale']>b['scale']
    if 'تمرين تشخيصي إضافي' in label:
        assert a['effects'][1]==pytest.approx(b['effects'][1])
