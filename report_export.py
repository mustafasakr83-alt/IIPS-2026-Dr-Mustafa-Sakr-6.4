"""Generate a right-to-left, printable PDF from current simulation results."""
from html import escape
from workflow import TIME_NOTE

def pdf_report(sector, year0, year1, shock, results, policy_rows, direct):
    from weasyprint import HTML
    def fmt(x):return f'{float(x):,.2f}'
    def row(a,b):return f'<tr><th>{escape(str(a))}</th><td dir="ltr">{escape(str(b))}</td></tr>'
    if hasattr(results,'columns'):
        metrics='<thead><tr>'+''.join('<th>'+escape(str(k))+'</th>' for k in results.columns)+'</tr></thead><tbody>'
        for _,r in results.iterrows():
            metrics+='<tr>'+''.join('<td>'+escape(str(v) if j==0 else fmt(v))+'</td>' for j,v in enumerate(r))+'</tr>'
        metrics+='</tbody>'
        units='الآثار النقدية بمليار دينار، والعمالة بعدد الوظائف.'
    else:
        metrics=''.join(row(k,fmt(v)) for k,v in results.items())
        units='الآثار النقدية بمليون دينار، والعمالة بعدد الوظائف.' 
    policies=''.join(f'<tr><td>{escape(str(p.get("instrument","")))}</td><td>{escape(str(p.get("owner","")))}</td><td>{escape(str(p.get("description","")))}</td><td dir="ltr">{fmt(p.get("cost",0))}</td></tr>' for p in policy_rows)
    html=f'''<!doctype html><html lang="ar" dir="rtl"><meta charset="utf-8"><style>
    @page{{size:A4 landscape;margin:14mm 12mm}}body{{font-family:"DejaVu Sans",sans-serif;direction:rtl;color:#15334c;font-size:11px;line-height:1.75}}
    h1{{font-size:20px;color:#0b4765;border-bottom:3px solid #168f93;padding-bottom:12px}}h2{{font-size:14px;color:#087f82;margin-top:24px}}
    .sub{{color:#49677a}}table{{border-collapse:collapse;width:100%;margin-top:9px;table-layout:fixed}}th,td{{padding:8px 10px;border-bottom:1px solid #d5e5ed;text-align:right;overflow-wrap:anywhere}}th{{background:#e8f4f5}}.note{{background:#f4f7f8;padding:12px;margin-top:20px;border-right:4px solid #148b8e}}
    .small{{font-size:9px}}tr{{break-inside:avoid}}</style><body>
    <h1>المنصة التدريبية لمحاكاة تصميم السياسات الصناعية</h1>
    <p class="sub">إعداد: د. مصطفى صقر | مستشار اقتصادي بوكالة الاتحاد الافريقي للتنمية<br>mustafa.sakr83@gmail.com</p>
    <h2>تقرير نتائج المحاكاة: {escape(sector)}</h2>
    <p>أفق المستهدفات (ليس فترة تراكم الأثر): {int(year0)} إلى {int(year1)} | الصدمة الاستثمارية: {fmt(shock)} مليون دينار عراقي | السيناريو: افتراضي تدريبي</p>
    <p class="note">{escape(TIME_NOTE)}</p><h2>الآثار الاقتصادية المحاكاة</h2><table>{metrics}</table>
    <h2>حزمة السياسات المدخلة للقطاع</h2><table><tr><th>الأداة</th><th>الجهة المسؤولة</th><th>آلية التنفيذ</th><th>مليار دينار</th></tr>{policies or '<tr><td colspan="4">لا توجد إجراءات مدخلة لهذا القطاع.</td></tr>'}</table>
    <p>إجمالي الإنفاق المباشر: {fmt(direct)} مليار دينار</p>
    <div class="note small">البيانات المستخدمة في هذه المنصة عبارة عن قيم تقديرية لأغراض التدريب والمحاكاة، وتحتاج إلى تحديث قبل استخدامها فعلياً في صياغة السياسة الصناعية العراقية. تكاليف حزم السياسات منفصلة عن الصدمة الاستثمارية ولا تُضاف إليها تلقائياً. {escape(units)}</div>
    </body></html>'''
    return HTML(string=html).write_pdf()
