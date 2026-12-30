"""Generate a local, searchable report on all shifted comparisons."""
from cohort import *
from html import escape
d=read('joined_predictions.csv').merge(read('after_block.csv')[['id','path','first','common_steps']],on='id').merge(read('paths.csv')[['id','prev','prev_token','other_token','wait_steps']],on='id')
v=js.loads((D/'vocab.json').read_bytes())
def tok(n):return escape(repr(v[str(n)])) if str(n) in v else 'ID '+str(n)
def mark(n):return ['ошибка','верно'][n]
tags={'same':'Блок совпал','partner':'Изменилась другая позиция пары','target':'Изменился отложенный токен','third':'Изменилась третья позиция'}
end={'chosen':'другой выбор при тех же прогнозах','predicted_token':'различие прогнозов','confidence':'различие вероятностей','identical_until_end':'оставшийся путь совпал'}
cards=[]
for r in d.itertuples():
    effect={-1:'Регрессия',1:'Исправление',0:'Одинаковая оценка'}[r.effect]
    name='QuMix' if r.mode=='Q' else 'dLLM-KVQ'
    cards.append(f"""<article data-search="{r.id} {escape(r.uid)}" data-mode="{r.mode}" data-kind="{r.kind}" data-effect="{r.effect}" data-path="{r.path}">
<h2>#{r.id} · {escape(r.uid)} · {name} · {r.kind}</h2>
<strong class="s{r.effect}">{effect}</strong> · начало блока {r.bl} · шаг решения {r.step}
<p>На предыдущем шаге открылась позиция {r.prev} с токеном <code>{tok(r.prev_token)}</code>. У позиции {r.pos} прогноз <code>{tok(r.old)}</code> ({r.p0:.3f}) → <code>{tok(r.at1)}</code> ({r.p1:.3f}).</p>
<p>Модель переноса рекомендовала <b>{'подождать' if r.cross_plus>0 else 'записать'}</b>. Балл полезности {r.cross_plus:+.3f}, оценка риска изменения токена {r.cross_risk_plus:.3f}.</p>
<section><div>Записать сейчас · <b>{mark(r.now_grade)}</b><br>Записано <code>{tok(r.at1)}</code></div>
<div>Подождать · <b>{mark(r.wait_grade)}</b><br>Сначала позиция {r.other} с <code>{tok(r.other_token)}</code>. Через {r.wait_steps} шаг. записано <code>{tok(r.wait_token)}</code></div></section>
<p>{tags[r.path]}. После блока совпало шагов — {r.common_steps}. Далее — {end[r.first]}.</p></article>""")
page="""<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>H138 · Ветви после одного шага</title><style>
body{font:16px/1.5 Segoe UI,sans-serif;max-width:1060px;background:#eff4f7;color:#142f48;margin:auto;padding:20px}
h1,h2{line-height:1.13}h2{font-size:20px;overflow-wrap:anywhere}select,input,button{padding:9px;max-width:100%;font:inherit;background:white;border:1px solid #9db3c7;border-radius:6px}
nav{display:flex;flex-wrap:wrap;gap:8px;align-items:center}article{background:white;border-radius:12px;padding:18px;margin:17px auto}section{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}div{background:#edf5f9;padding:12px}code{white-space:pre-wrap;overflow-wrap:anywhere;background:#fff2cb;padding:2px}.s1{color:#057059}.s-1{color:#a63617}@media(max-width:700px){section{display:block}}
</style><h1>H138 · Что дала дополнительная отсрочка</h1>
<p>304 сравнения со сдвигом точки отсчёта. Тип Pure или Mixed определён на шаге выбора. Ветви могут различаться и по последующим вмешательствам. Оценки относятся к полным продолжениям.</p>
<nav><input id="search" placeholder="ID или задача" aria-label="Поиск"><select id="mode"><option value="">Оба квантователя</option><option value="Q">QuMix</option><option value="K">dLLM-KVQ</option></select>
<select id="kind"><option value="">Оба типа</option><option>Pure</option><option>Mixed</option></select>
<select id="effect"><option value="">Все исходы</option><option value="1">Исправление</option><option value="-1">Регрессия</option><option value="0">Без изменения</option></select>
<select id="path"><option value="">Все блоки</option><option value="same">Блок совпал</option><option value="target">Сменился отложенный токен</option><option value="partner">Сменился второй</option><option value="third">Сменилась третья позиция</option></select>
<button id="reset">Сбросить</button><b id="num"></b></nav>""" + ''.join(cards)+"""<script>
const fields=Array.from(document.querySelectorAll('select,input'));
function filter(){let n=0; for(const t of document.querySelectorAll('article')){t.hidden=!fields.every(x=>!x.value||(x.id==='search'?t.dataset.search.includes(x.value.trim()):t.dataset[x.id]===x.value));n+=!t.hidden}document.getElementById('num').textContent=n+' / 304'}
fields.forEach(x=>x.oninput=filter);document.getElementById('reset').onclick=()=>{fields.forEach(x=>x.value='');filter()};filter();
</script></html>"""
(D/'H138_Cases.html').write_text(page,encoding='utf-8')
print('case cards',len(cards))
