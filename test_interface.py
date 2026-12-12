"""Static regressions; optional real Streamlit AppTest integration suite."""
import ast
from pathlib import Path
import tomllib
import pytest
ROOT = Path(__file__).resolve().parent


def test_magic_disabled():
    config = tomllib.loads((ROOT / '.streamlit/config.toml').read_text())
    assert config['runner']['magicEnabled'] is False


def test_no_bare_conditional_expressions():
    tree = ast.parse((ROOT / 'streamlit_app.py').read_text())
    assert not any(isinstance(n, ast.Expr) and isinstance(n.value, ast.IfExp) for n in ast.walk(tree))


def test_all_modules_real_streamlit():
    pytest.importorskip('streamlit')
    pytest.importorskip('pyarrow')
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(ROOT / 'streamlit_app.py'), default_timeout=60).run()
    assert not app.exception
    from workflow import MENU
    pages=MENU
    assert len(pages) == 14
    for page in pages:
        next(b for b in app.button if b.key=='nav_'+page).click().run()
        assert not app.exception, (page, list(app.exception))
        assert 'DeltaGenerator' not in '\n'.join(str(x.value) for x in app.markdown)


class State(dict):
    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__


class StubUI:
    """Execute real page calculations and exports, without the Streamlit renderer."""
    def __init__(self, page, choices=None):
        self.page = page
        self.choices = choices or {}
        self.session_state = State(workflow_page=page)
        self.sidebar = self
        self.column_config = self
        self.messages = []
        self.downloads = {}
    def __enter__(self): return self
    def __exit__(self, *args): pass
    def cache_resource(self, f): return f
    def columns(self, widths): return [self] * (widths if isinstance(widths, int) else len(widths))
    def form(self, *args, **kw): return self
    def expander(self, *args, **kw): return self
    def radio(self, label, options, **kw): return self.page
    def selectbox(self, label, options, index=0, **kw): return self.choices.get(label, self.session_state.get(kw.get('key'),list(options)[index]))
    def number_input(self, label, *args, **kw): return self.choices.get(label, self.session_state.get(kw.get('key'),kw.get('value', args[2] if len(args)>2 else 0)))
    def slider(self, label, *args, **kw): return self.choices.get(label, self.session_state.get(kw.get('key'),kw.get('value', args[2] if len(args)>2 else 0)))
    def multiselect(self, label, options, default=None, **kw): return default
    def checkbox(self, label, value=False, **kw): return value
    def text_area(self, label, value='', **kw): return value
    def data_editor(self, d, **kw): return d.copy()
    def button(self, label, **kw): return self.choices.get(label, False)
    def form_submit_button(self, *args, **kw): return False
    def file_uploader(self, *args, **kw): return None
    def download_button(self, label, data, *args, **kw): self.downloads[kw.get('file_name', args[0] if args else label)] = data
    def error(self, message): self.messages.append(('error', message))
    def warning(self, message): self.messages.append(('warning', message))
    def success(self, message): self.messages.append(('success', message))
    def __getattr__(self, name):
        if name in {'set_page_config','markdown','title','caption','info','image','metric','dataframe','plotly_chart','write','TextColumn','NumberColumn','subheader'}:
            return lambda *args, **kw: None
        raise AttributeError(name)


PAGES = ['لوحة القيادة','الأهداف الوطنية','تشخيص القطاعات','إعدادات المحاكاة','تصميم حزمة السياسات','أثر حزمة السياسات','المحاكاة القطاعية','التخطيط العكسي','المفاضلة بين القطاعات','حساسية سعر الصرف','التمويل','التقارير','تحديث قاعدة البيانات','إدارة المشروعات']


@pytest.mark.parametrize('page', PAGES)
def test_page_logic_smoke(page, monkeypatch):
    import sys, runpy
    ui = StubUI(page)
    monkeypatch.setitem(sys.modules, 'streamlit', ui)
    runpy.run_path(str(ROOT / 'streamlit_app.py'), run_name='__main__')
    assert not [m for m in ui.messages if m[0]=='error']
    assert ('IIPS_Project.json' in ui.downloads) == (page != 'لوحة القيادة')
    if page == 'التقارير':
        assert ui.downloads['IIPS_Report.xlsx'].startswith(b'PK')
        assert ui.downloads['IIPS_Simulation_Results.csv'].startswith(b'\xef\xbb\xbf')


@pytest.mark.parametrize('target,amount,expected',[(0,1000.,'success'),(0,1e14,'warning'),(3,1000.,'error')])
def test_reverse_branches(target, amount, expected, monkeypatch):
    import sys, runpy
    ui = StubUI('التخطيط العكسي', {'الهدف': target, 'مقدار الزيادة/الخفض المطلوب باتجاه الهدف': amount})
    monkeypatch.setitem(sys.modules, 'streamlit', ui)
    runpy.run_path(str(ROOT / 'streamlit_app.py'), run_name='__main__')
    assert any(m[0]==expected for m in ui.messages)
