"""Render paired outcomes with context known at the decision separated from later text."""
from analyze import *
import html
c=pd.read_csv(D/'controls_annotated.csv',keep_default_na=False)
arms=pd.read_csv(D/'arms.csv',keep_default_na=False).set_index(['id','arm'])
def e(t):return html.escape(str(t))
def tok(x):return e(repr(x))
def tag(x):return ('QuMix' if x=='Q' else 'dLLM-KVQ')
def example(v,key,label):
    t=arms.loc[v.id,key];value='верно' if t.score else 'ошибка'
    reason='лимит' if not t.eos else 'выражение' if t.reason.startswith('checked') else 'ответ '+str(t.pred)
    return f'<div><strong>{label} · {key} · {value}</strong><p>{e(reason)} · {t.n} токенов</p><pre>{e(t.prior+t.before)}<mark>{e(t.token)}</mark>{e(t.after+t.next_text)}</pre><details><summary>Конец генерации</summary><pre>{e(t["tail"])}</pre></details></div>'
cards=[]
for r in c.sort_values(['id','side']).itertuples():
    title={1:'Пересмотр помог',-1:'Пересмотр навредил',0:'Оценка та же'}[r.effect]
    tl=' → '.join(f'{tok(text(i))} ({p:.2f})' for i,p in js.loads(r.sequence))
    cards.append(f"""<article id="i{r.id}{r.side}" data-mode="{r.mode}" data-kind="{r.kind}" data-effect="{r.effect}" data-fast="{r.fast}" data-change="{r.changed}" data-id="{r.id} {e(r.uid)}">
<h2>{e(r.uid)} · {tag(r.mode)} · {r.kind} · #{r.id}{r.side}</h2>
<b class="v{r.effect}">{title}</b> · блок с позиции {r.bl} · отложена {r.side} ({r.pos}) · ожидание {r.wait}
<p>Первой записана позиция {r.other} с токеном <code>{tok(r.partner_text)}</code>. Слева от стрелки исходный прогноз. В скобках уверенность лидера на каждом шаге.</p>
<pre>{tl}</pre><p>До записи добавились <code>{e(r.context)}</code>. Других различий в готовом блоке — {r.n_diff}.</p>
<section>{example(r,r.natural,'Свободная запись')}{example(r,r.forced,'Сохранение')}</section></article>""")
page="""<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>H137 · 74 сравнения</title>
<style>body{font:16px/1.5 Segoe UI,sans-serif;background:#eff4f7;color:#123048;max-width:1180px;padding:20px;margin:auto}h1,h2{line-height:1.2}h2{font-size:20px}input,select,button{padding:9px;max-width:100%;border:1px solid #9db3c7;border-radius:6px;background:white;font:inherit}nav{display:flex;flex-wrap:wrap;gap:6px;align-items:center}article{padding:20px;background:white;border-radius:10px;margin-top:18px}pre,code{font:14px/1.6 Consolas,monospace;white-space:pre-wrap;overflow-wrap:anywhere;background:#f2f6fa}pre{padding:12px}summary{cursor:pointer}section{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:15px}mark{background:#ffdf91}b.v1{color:#03715e}b.v-1{color:#ad341f}@media(max-width:720px){section{display:block}}</style>
<h1>H137 · Ветви с одинаковой историей</h1>
<p>37 развилок, две отложенные позиции на каждую. Жёлтым выделена проверяемая запись. Тексты ниже показывают уже готовый контекст, включая слова, которые ещё не были известны при выборе. Номера задач внутренние.</p>
<nav><input id="find" placeholder="ID или задача" aria-label="ID или задача">
<select id="mode"><option value="">Оба квантователя</option><option value="Q">QuMix</option><option value="K">dLLM-KVQ</option></select>
<select id="kind"><option value="">Все типы</option><option>Pure</option><option>Mixed</option></select>
<select id="effect"><option value="">Все исходы</option><option value="1">Помог</option><option value="-1">Навредил</option><option value="0">Та же оценка</option></select>
<select id="fast"><option value="">Любое ожидание</option><option value="1">Один шаг</option><option value="0">Дольше</option></select>
<select id="change"><option value="">Все записи</option><option value="1">Смена значения</option><option value="0">Без смены</option></select><button id="reset">Сбросить</button><strong id="num"></strong></nav>
""" + ''.join(cards)+"""<script>
const fields=Array.from(document.querySelectorAll('select,input'));
function filter(){let n=0; for(const t of document.querySelectorAll('article')){t.hidden=!fields.every(x=>!x.value||(x.id==='find'?t.dataset.id.includes(x.value.trim()):t.dataset[x.id]===x.value));n+=!t.hidden}document.getElementById('num').textContent=n+' / 74'}
fields.forEach(x=>x.oninput=filter);document.getElementById('reset').onclick=()=>{fields.forEach(x=>x.value='');filter()};filter();
</script></html>"""
(D/'H137_Cases.html').write_text(page,encoding='utf-8')
print('case cards',len(cards))
