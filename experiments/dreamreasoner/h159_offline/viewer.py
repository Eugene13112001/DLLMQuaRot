from html import escape as esc
import pandas as pd
style="""
details{padding:10px 0;border-bottom:1px solid #d5e0e9} summary{font-weight:550;cursor:pointer}
summary:hover{color:#08685a}
code{background:#e8f4f3;padding:2px 6px;border-radius:4px}
pre{white-space:pre-wrap;overflow-wrap:anywhere;font:15px/1.45 Consolas,monospace}
mark{background:#ffdf89}label{display:inline-block;margin:4px}select,input{font:inherit;max-width:100%;padding:5px;border:1px solid #9aafbd;border-radius:5px}form{background:#eef6fa;padding:10px}
@media print{form,details:not([open]){display:none}}
"""
def show():
 d=pd.read_csv('examples.csv.gz',keep_default_na=False)
 def q(x):return esc(str(x))
 from pathlib import Path
 import json
 v=json.loads(Path('next.json').read_bytes())
 a1=pd.read_csv('pairs.csv.gz').set_index('id')
 def after(r):return q(repr(v[str(int(a1.loc[r.id,r.side+'next_id']))]))
 arr=['<h2>Проверка конкретных связей</h2><p>Видимая часть текущего блока отмечает кандидатов [L] и [R], остальные маски показаны точками. Для каждой позиции цветом выделен записанный токен из предыдущего блока с наиболее похожим вектором. Его текст приведён с небольшим окружением. Переключатель позволяет сравнить слои. Координаты отсчитаны от начала генерации.</p><form onsubmit="return false"><label>Поиск <input placeholder="ID, задача, токен"></label><label>Группа <select><option value="">Все</option><option>Pure</option><option>Mixed</option></select></label><label>Квантователь <select><option value="">Оба</option><option>QuMix</option><option>dLLM-KVQ</option></select></label><label>Изменения <select><option value="">Все</option><option value="1">Обе позиции</option><option value="0">Менее двух</option></select></label><label>Слой <select><option>35</option><option>26</option><option>17</option><option>8</option></select></label><output></output></form>']
 for i,g in d.groupby('id'):
  a=g.iloc[0];mode={'K':'dLLM-KVQ','Q':'QuMix'}[a['mode']]
  arr.append(f'<details data-m="{mode}" data-k="{a.kind}" data-y="{a.mutual}"><summary>#{i} · {q(a.uid)} · {mode} · {a.kind} · смен прогнозов {int(g.changed.sum()/4)}</summary><pre>{q(a.visible)}</pre>')
  for l,h in g.groupby('layer'):
   arr.append(f'<section data-l="{l}"'+(' hidden' if l!=35 else '')+'>')
   for r in h.itertuples():
    arr.append(f'<strong>{r.side} · {r.current}</strong> прогноз <code>{q(repr(r.forecast))}</code> с уверенностью {r.p:.3f}, '+('изменился' if r.changed else 'сохранился')+f' через шаг при отсрочке. Новый прогноз <code>{after(r)}</code>.<br>Ближайшая позиция {r.previous} · блоков назад {r.lag} · cos {r.sim:.3f} · <code>{q(repr(r.token))}</code><pre>{q(r.before)}<mark>{q(r.token)}</mark>{q(r.after)}</pre>')
   arr.append('</section>')
  arr.append('</details>')
 arr.append("""<script>
const f=document.querySelector('form'),[q,k,m,y,l]=f.elements,ds=[...document.querySelectorAll('details')];
function filterRows(){let n=0; for(const d of ds){
 const a=d.dataset; d.hidden=!!((k.value&&a.k!==k.value)||(m.value&&a.m!==m.value)||(y.value&&a.y!==y.value)||(q.value&&!d.textContent.toLowerCase().includes(q.value.toLowerCase().trim())));
 if(!d.hidden)n++;for(const s of d.querySelectorAll('section'))s.hidden=s.dataset.l!==l.value
}f.querySelector('output').textContent=n+' / '+ds.length}
f.oninput=filterRows;filterRows()
</script>""")
 return ''.join(arr)
