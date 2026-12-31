"""Assemble the private, standalone H168 diagnostics report after analysis.py."""
from pathlib import Path
import numpy as np
import pandas as pd
import zipfile,html,hashlib,shutil,json
from markdown_it import MarkdownIt

base=Path.cwd()/'out'
o=base/'h168_diagnostics'
dl=Path.home()/'Downloads'
src=Path(__file__).resolve().parent
s=pd.read_csv(o/'states.csv')
e=s.query("role=='E'")
f=pd.read_csv(o/'timeline.csv')
l=pd.read_csv(o/'layers.csv')
m=pd.read_csv(o/'single_operand.csv')
assert len(s)==88 and len(e)==44 and len(l)==3168 and len(f)==1350 and len(pd.read_csv(o/'patches.csv.gz'))==25344
assert s.state.nunique()==78 and e.state.nunique()==39 and s.uid.nunique()==19
assert (e.hidden.sum(),e.all_top_match.sum(),e.q_show_correct.sum())==(43,39,37)
assert e[e.all_top_match==1].q_show_correct.sum()==33
assert e[e.kind=='same'].q_show_correct.sum()==26
assert ((e.q_show_correct==1)&(e.bf_show_correct==1)&(e.bf_correct==0)).sum()==28
assert e.q_visible_correct.sum()==40 and e.q_end_correct.sum()==36
assert s.loc[s.recorded_native==0,'source'].eq('Rank').all()
assert (e.loc[e.n_hidden>=2,'q_single_att_max_ok'].sum(),e.loc[e.n_hidden>=2,'q_single_any_ok'].sum())==(11,24)
assert sum(f[(f.model=='q')&f.id.str.endswith('E')&(f.offset==1)].correct)==23
esc=html.escape
def num(x):
    return f'{x:+.3f}'.rstrip('0').rstrip('.').replace('.',',')
def top(x):
    return str(int(x-15)) if 15<=x<=24 else 'ID '+str(int(x))
def yn(x):
    return 'сейчас' if x else 'позже'
def plot(sub):
    a,b=sub.q_lens.to_numpy(),sub.bf_lens.to_numpy()
    lim=max(abs(np.r_[a,b]).max(),1)
    def line(v,c):
        points=' '.join(f'{40+18*i:.1f},{85-70*y/lim:.1f}' for i,y in enumerate(v))
        return f'<polyline points="{points}" stroke="{c}" fill="none" stroke-width="2.5"/>'
    return f'<svg viewBox="0 0 700 190"><path d="M40 85H670" stroke="#a1b5b4"/><text x="0" y="90">0</text><text x="0" y="20">{lim:.1f}</text><text x="40" y="181">1</text><text x="330" y="181">слой</text><text x="650" y="181">36</text>{line(a,"#ac4c17")}{line(b,"#007c76")}</svg>'
cases=[]
for r in s.itertuples():
    title='QuMix' if r.mode=='Q' else 'dLLM-KVQ'
    role='ошибка' if r.role=='E' else 'контроль'
    steps=f[(f.id==r.id)&(f.model=='q')]
    sub=m[(m.id==r.id)&(m.model=='q')].sort_values('pos')
    timeline=''.join(f'<tr><td>+{u.offset}</td><td>{u.visible}/{r.n_ops}</td><td>{top(u.top)}</td><td>{num(u.margin)}</td><td>{u.ops*100:.2f}%</td></tr>' for u in steps.itertuples())
    single=''.join(f'<tr><td>{u.pos}</td><td>{top(u.top_pre)} → {top(u.actual)}</td><td>{u.attention*100:.2f}%</td><td>{num(u.gain)}</td><td>{top(u.top_after)}</td></tr>' for u in sub.itertuples())
    if single:
        single='<h4>По одной цифре операнда</h4><table><tr><th>Позиция</th><th>Прогноз → запись</th><th>Внимание</th><th>Сдвиг</th><th>Новый прогноз результата</th></tr>'+single+'</table>'
    cases.append(f"""<details class="{r.role}" data-mode="{r.mode}"><summary><b>{r.id}</b> · {title} · {esc(r.uid)} · {role} &nbsp; {esc(r.eq)} = {r.val}</summary>
    <p>Верное значение <b>{r.correct}</b>. В позиции {r.position} записано <b>{r.written_digit}</b>, нужно <b>{r.target_digit}</b>. Источник {r.source}. Скрыто {r.n_hidden} цифр операндов, прогноз расходился с последующей записью у {r.pending_wrong}.</p>
    <table><tr><th>Условие</th><th>Прогноз</th><th>Отрыв</th><th>Выбор</th></tr>
    <tr><td>K4/V4</td><td>{top(r.q_top)}</td><td>{num(r.q_margin)}</td><td>{yn(r.q_now)}</td></tr>
    <tr><td>BF16</td><td>{top(r.bf_top)}</td><td>{num(r.bf_margin)}</td><td>{yn(r.bf_now)}</td></tr>
    <tr><td>Показ операндов K4/V4</td><td>{top(r.q_show_top)}</td><td>{num(r.q_show_margin)}</td><td>—</td></tr>
    <tr><td>Показ операндов BF16</td><td>{top(r.bf_show_top)}</td><td>{num(r.bf_show_margin)}</td><td>—</td></tr></table>
    <p>Позиции в архиве {r.recorded_set}. При едином правиле K4/V4 {r.native_set}, BF16 {r.bf_set}.</p>
    {single}<h4>Проекция на разницу двух логитов</h4><b style="color:#ac4c17">K4/V4</b> · <b style="color:#007c76">BF16</b> · косинус в слоях 25–36 равен {r.late_cos:.5f}
    {plot(l[l.id==r.id])}
    <h4>Воспроизведение блока K4/V4</h4><table><tr><th>Шаг</th><th>Видно в блоке</th><th>Прогноз</th><th>Отрыв</th><th>Внимание к операндам</th></tr>{timeline}</table></details>""")
body=MarkdownIt('commonmark',{'html':False}).enable('table').render((src/'README.md').read_text('utf8'))
page="""<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>H168 · Момент записи цифры</title>
<style>body{font:17px/1.53 system-ui;color:#172e40;background:#f8fafb;max-width:980px;padding:3vw;margin:auto}nav{display:flex;justify-content:space-between;border-bottom:1px solid #acbdc2;padding-bottom:16px}a,h2{color:#08665d}h1,h2{line-height:1.2;letter-spacing:-.03em}h2{margin-top:1.9em}p,li{max-width:87ch}li{margin:1em 0}table{border-collapse:collapse;font:15px/1.4 system-ui;width:100%;display:block;overflow:auto;font-variant-numeric:tabular-nums}th,td{text-align:right;border-bottom:1px solid #cdd9dc;padding:9px 14px}th:first-child,td:first-child{text-align:left;width:60%}th{background:#e2eeef}details{border-left:4px solid #007c76;padding:13px;margin:9px 0;background:white;overflow-wrap:anywhere}details.E{border-color:#b55219}summary,select{cursor:pointer}select,input{font:inherit;padding:5px;border:1px solid #88a6ab;max-width:92%}svg{display:block;width:100%;max-width:765px}#tools{position:sticky;top:0;padding:12px 0;background:#f8fafb}#tools>*{margin:3px}tr,svg{break-inside:avoid}@media print{body{font-size:11pt}#tools,nav{display:none}details:not([open]){display:none}}</style>
<nav id="top"><b>DreamReasoner · H168</b><a href="#cases">Все 88 состояний ↓</a></nav>"""+body+"""
<h2 id="cases">Разбор каждого состояния</h2><p>Позиции в блоке нумеруются с нуля. Отрыв выше нуля означает преимущество правильной цифры над альтернативной. Победить может и третий токен. У промежуточных слоёв показана проекция нормированного представления на разность двух выходных весов. Она может отличаться от конечных логитов из-за округления. Внимание показано в среднем по слоям и головам.</p>
<div id="tools"><select id="method"><option value="">Оба квантователя</option><option value="Q">QuMix</option><option value="K">dLLM-KVQ</option></select><select id="role"><option value="">Все</option><option value="E">Ошибки</option><option value="C">Контроль</option></select><input id="q" placeholder="ID, задача, выражение"><b id="count"></b></div>"""+''.join(cases)+"""
<a href="#top">В начало ↑</a><script>const el=id=>document.getElementById(id);function filterCases(){let n=0;for(const c of document.querySelectorAll('details')){c.hidden=!!((el('method').value&&el('method').value!==c.dataset.mode)||(el('role').value&&el('role').value!==c.className)||!c.querySelector('summary').textContent.toLowerCase().includes(el('q').value.trim().toLowerCase()));if(!c.hidden)n++}el('count').textContent=n+' / 88'}document.getElementById('tools').addEventListener('input',filterCases);filterCases()</script></html>"""
(o/'H168.html').write_text(page,encoding='utf8')
for name in ['README.md','analysis.py','extract.py','bundle.py']:
    shutil.copyfile(src/name,o/name)
shutil.copyfile(dl/'H168_diagnostics88.zip',o/'H168_diagnostics88.zip')
shutil.copyfile(base/'h168_offline/jobs.json.gz',o/'jobs.json.gz')
for name in ['probe168.py','branch.py','run.py']:
    shutil.copyfile(src.parent/'h168_ext1'/name,o/name)
h=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
files=[f for f in sorted(o.iterdir()) if f.is_file() and f.name!='SHA256.txt']
(o/'SHA256.txt').write_text(''.join(f'{h(f)}  {f.name}\n' for f in files),encoding='utf8')
shutil.copyfile(o/'H168.html',dl/'H168.html')
dest=dl/'H168_Offline.zip'
with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
    for f in files+[o/'SHA256.txt']:z.write(f,f.name)
with zipfile.ZipFile(dest) as z:
    assert z.testzip() is None
    for f in files:assert hashlib.sha256(z.read(f.name)).hexdigest()==h(f)
print(dest,dest.stat().st_size,h(dest),len(cases))
