import json, io
import pytest
import openpyxl
from project_store import *
from model2 import baseline

@pytest.fixture(scope='module')
def project():
    raw=DEFAULT_BOOK.read_bytes(); m=checked_model(raw)
    s=dict(targets=baseline(m).tolist(),weights=[20,30,20,15,15],diagnoses={'S07':{'المهارات':75}},shock=1000000.,base_year=2024,target_year=2030,sector_config=defaults(m),govcap=10000.,policy_rows=[],policy_assumptions={'S07':{'gas':80}},policy_evidence={'S07':'افتراض تدريبي'},page_values={'التخطيط العكسي|الهدف':2})
    return raw,m,s

def test_roundtrip(project):
    raw,m,s=project
    restored,model,state=restore_project(dump_project(s,raw))
    assert restored==raw
    assert np.array_equal(model['baseline'],m['baseline'])
    pd.testing.assert_frame_equal(state['sector_config'],s['sector_config'])
    for k in KEYS:
        if k!='sector_config': assert state[k]==s[k]

def test_bad_workbook():
    with pytest.raises(Exception): checked_model(b'not excel')

def test_bad_weights(project):
    raw,m,s=project; s=dict(s,weights=[0]*5)
    with pytest.raises(ValueError): restore_project(dump_project(s,raw))

def test_changed_data(project):
    raw,m,s=project
    # Edit the cached sheet XML directly: preserve all other formula caches.
    import zipfile, xml.etree.ElementTree as ET
    ns={'x':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
    with zipfile.ZipFile(io.BytesIO(raw)) as src:
        wb=openpyxl.load_workbook(io.BytesIO(raw),read_only=True)
        path='xl/worksheets/sheet'+str(wb.sheetnames.index('الخط_الأساسي')+1)+'.xml'; wb.close()
        out=io.BytesIO()
        with zipfile.ZipFile(out,'w') as dest:
            for item in src.infolist():
                data=src.read(item.filename)
                if item.filename==path:
                    root=ET.fromstring(data); val=root.find('.//x:c[@r="C4"]/x:v',ns); val.text=str(m['baseline'][0]+12345); data=ET.tostring(root,encoding='utf-8')
                dest.writestr(item,data)
    updated=checked_model(out.getvalue()); assert updated['baseline'][0]==m['baseline'][0]+12345

def test_bad_structure(project):
    raw,m,s=project
    blob=json.loads(dump_project(s,raw)); blob['state']['sector_config'][0]['code']='BAD'
    with pytest.raises(ValueError): restore_project(json.dumps(blob).encode())


def test_legacy_credit_migration(project):
    raw,m,s=project
    s=dict(s,policy_rows=[{'sector':'S07','constraint':'التمويل','instrument':'ضمانات ائتمانية','cost':150.,'kind':'ضمان ائتماني'},{'sector':'S07','constraint':'المهارات','instrument':'تدريب مهني متخصص','cost':10.,'kind':'إنفاق مباشر','owner':'وزارة الصناعة والشركاء','description':'تدريب العاملين'}],page_values={'التمويل|نسبة الخسارة الصافية المتوقعة من الضمان %':10,'global|case_amount':1e6})
    _,_,restored=restore_project(dump_project(s,raw))
    assert len(restored['policy_rows'])==1
    assert restored['policy_rows'][0]['owner']=='وزارة الصناعة والشركاء'
    assert restored['policy_assumptions']==s['policy_assumptions']
    assert restored['page_values']=={'global|case_amount':1e6}
    _,_,again=restore_project(dump_project(restored,raw))
    assert again['policy_rows']==restored['policy_rows']
