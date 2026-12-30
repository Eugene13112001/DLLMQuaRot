"""Self-contained, escaped, read-only view of the 133 comparisons."""
from pathlib import Path
import gzip,orjson,json
import pandas as pd
from html import escape
D=Path(__file__).resolve().parent
def read(n):return pd.read_csv(D/n,keep_default_na=False)
g=read('sequence.csv')
w=read('windows.csv.gz').set_index('case')
cur=read('current.csv.gz').set_index('row')
texts={x['key']:x['text'] for x in map(orjson.loads,gzip.open(D/'branches.jsonl.gz'))}
mode={'K':'dLLM-KVQ','Q':'QuMix'}
place={'current_alone':'В этом блоке без других правок','current_with_more':'В этом блоке с другими правками','at_next':'При следующем вмешательстве','after_next':'Ещё позже'}
end=dict(geometry='Геометрия',count='Подсчёт',algebra='Алгебра',loop='Периодический хвост',unfinished='Лимит без периода',review='Проверить оценку',arithmetic='Арифметика',guess='Догадка',output='Перенос ответа')
types=dict(both='обе',a='только a',b='только b',neither='ни одна')
h=['''<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>H134 · 133 развилки</title><style>
*{box-sizing:border-box}body{max-width:1220px;margin:auto;background:#f2f5f8;color:#142f48;font:16px/1.5 Segoe UI,Arial;padding:18px}h1,h2{line-height:1.15}
nav{display:flex;flex-wrap:wrap;gap:6px;position:sticky;top:0;background:#16334c;padding:12px;border-radius:8px;align-items:center;color:white;z-index:1}
input,select,button{padding:7px;max-width:100%;border:0;border-radius:4px;font:inherit}article{background:white;padding:22px;margin-top:18px;border-radius:9px;scroll-margin-top:160px}
section{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:15px}pre{white-space:pre-wrap;overflow-wrap:anywhere;max-height:430px;overflow:auto;background:#f6f7fa;padding:12px;font:15px/1.45 Consolas,monospace}
b{color:#006556}strong{color:#a03920}summary,button{cursor:pointer}h3{margin:8px 0}article p{overflow-wrap:anywhere}
@media(max-width:720px){section{display:block}nav{position:static}body{padding:8px}article{padding:14px}}
</style><h1>H134 · 133 развилки на 62 задачах</h1>
<p>Номер # соответствует строке H133. Пара обозначает одинаковые конечные тексты. В A первой раскрыта позиция a, в B — b. Исправление означает, что оценка B выше. Оценки исходные, четыре спорных пары помечены. В разборе «первая» означает принятую ветвь, «вторая» — отклонённую. Текст может содержать ошибки.</p>
<p>Блок указан по смещению начала в токенах. Начало расхождения определено в порядке чтения. В каждом случае после отмеченного выбора происходили дополнительные вмешательства. Полные тексты можно раскрыть под фрагментами.</p>
<nav><input id="find" placeholder="Например, #304 или aime/79">''']
for key,opts,title in [('q',mode,'Оба квантователя'),('k',dict(Pure='Pure',Mixed='Mixed'),'Pure и Mixed'),('d',{'1':'Исправление','-1':'Регрессия'},'Оба исхода'),('p',place,'Все моменты'),('e',end,'Все концовки'),('u',types,'Смена прогноза через шаг')]:
    h.append(f'<select id="{key}"><option value="">{title}</option>'+''.join(f'<option value="{i}">{v}</option>' for i,v in opts.items())+'</select>')
h.append('<button id="reset">Сброс</button><span id="total"></span></nav>')
def pre(t):return '<pre>'+escape(str(t))+'</pre>'
for r in g.itertuples():
    a=cur.loc[r.row];b=w.loc[r.case]
    assert a.block==r.bl
    heading='<b>Исправление</b>' if r.delta==1 else '<strong>Регрессия</strong>'
    h.append(f'<article id="r{r.row}" data-q="{r.mode}" data-d="{int(r.delta)}" data-p="{r.placement}" data-e="{r.endclass}" data-k="{r.kind}" data-u="{r.response}" data-id="{r.row}">')
    h.append(f'<h2>#{r.row} · {mode[r.mode]} · {r.kind} · {heading}</h2><p>{escape(r.uid)} · пара {r.case} · {r.trace_pair_count} сравн. · {end[r.endclass]}'+(' · <strong>Есть обе ориентации исхода</strong>' if r.both_signs else '')+'</p>')
    h.append(f'<p><b>Принятая и отклонённая ветви.</b> {escape(r.note)}</p><p>{place[r.placement]}. Блок {r.bl}, шаг {r.step}. Позиции a = {r.A}, b = {r.B}. BF16 выбрал {r.bf_first}. Первое различие в токене {r.first}, через {r.blocks_to_first} блоков. Последующих вмешательств в A и B — {r.next_changes_A} и {r.next_changes_B}.</p>')
    h.append(f'<p>Смена лидера через шаг — {types[r.response]}. Смена значения к моменту записи — {types[r.changed_at_write]}. Ожидание a в B и b в A — {r.wait_a} и {r.wait_b} шагов. Других различий в блоке — {r.elsewhere}.</p>')
    h.append('<details><summary>Прогноз до выбора → через шаг → при записи</summary>'+pre(f'a    {a.initial_a} → {a.next_a} → {a.committed_a}\nb    {a.initial_b} → {a.next_b} → {a.committed_b}')+'</details><h3>Исходный блок</h3><section>'+pre('A · '+a.block_A)+pre('B · '+a.block_B)+'</section>')
    h.append('<h3>Общее начало перед первым различием</h3>'+pre(b.common)+'<section>')
    for tag,key,ok in [('A',r.left,r.goldA),('B',r.right,r.goldB)]:
        h.append('<div><h3>'+tag+(' · <b>принята</b>' if ok else ' · <strong>отклонена</strong>')+f' · {r.win_length if ok else r.fail_length} токенов</h3>'+pre(b.win if ok else b.loss)+'Концовка'+pre(b.end_win if ok else b.end_loss)+f'<details data-key="{escape(key)}"><summary>Весь текст {tag}</summary><pre></pre></details></div>')
    h.append('</section></article>')
h.append('<script>const texts='+json.dumps(texts,ensure_ascii=False).replace('<',r'\u003c')+''';
const $=id=>document.getElementById(id),items=[...document.querySelectorAll('article')],fields=['q','k','d','p','e','u'];
const ix=items.map(x=>x.textContent.toLowerCase());
function run(){const s=$('find').value.trim().toLowerCase();let n=0;
items.forEach((a,i)=>{a.hidden=fields.some(f=>$(f).value&&a.dataset[f]!==$(f).value)||(s.startsWith('#')?a.dataset.id!==s.slice(1):!ix[i].includes(s));if(!a.hidden)n++});
$('total').textContent=n+' / '+items.length}
document.querySelectorAll('details[data-key]').forEach(x=>x.ontoggle=()=>{if(x.open)x.querySelector('pre').textContent=texts[x.dataset.key]});
$('reset').onclick=()=>{[...fields,'find'].forEach(f=>$(f).value='');run()};
document.querySelector('nav').oninput=run;run();
</script></html>''')
(D/'H134_Cases.html').write_text('\n'.join(h),encoding='utf-8')
