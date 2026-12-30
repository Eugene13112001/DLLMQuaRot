from common import *
from html import escape
import sys,shutil
df=pd.read_csv(D/'events.csv').merge(pd.read_csv(D/'readable.csv')[['row','initial_a','initial_b','next_a','next_b','block_A','block_B']],on='row',validate='1:1').merge(pd.read_csv(D/'contexts.csv.gz')[['row','contextA','contextB']],on='row',validate='1:1')
def esc(v):return escape(str(v))
def card(r):
    status={1:'Исправление',-1:'Регрессия',0:'Без смены правильности'}.get(r.delta,'Нет оценки')
    change={'both':'Оба','neither':'Ни один','a':'Только a','b':'Только b'}[r.response]
    quant='QuMix' if r.mode=='Q' else 'dLLM-KVQ'
    win='Разошлись' if r.persist128==1 else 'Общий участок' if r.persist128==0 else 'Короткое окно'
    bf='BF16 → b' if r.bf_first==r.B else 'BF16 → a' if r.bf_first==r.A else 'BF16 → другая'
    score=lambda v:'нет оценки' if pd.isna(v) else ('верно' if v else 'ошибка')
    h='Без новых правок в окне' if r.no_followup else 'Окно с правками или неполное'
    attr=esc('|'.join([quant,r.kind,change,status,win,bf,h]))
    return f"""<section data-key="{attr}" data-name="{esc(str(r.row)+' '+r.uid)}" id="r{r.row}">
    <b>#{r.row} · {esc(r.uid)}</b> &nbsp; {quant} · {r.kind} · {bf} <strong class="s{int(r.delta) if pd.notna(r.delta) else 'na'}">{status}</strong>
    <p>Блок с позиции {r.bl} · шаг {r.step} · {h} · {win}</p>
    <p>Смена лидера при отсрочке — {change.lower()}. Позиция a ({r.A}) <code>{esc(r.initial_a)} → {esc(r.next_a)}</code> · b ({r.B}) <code>{esc(r.initial_b)} → {esc(r.next_b)}</code></p>
    <p>Из остальных {r.other} позиций сразу разошлись {r.shock_n}, при записи — {r.third_n}. Сходство на слое 26 — {r.cos26:.3f}</p>
    <div><aside>Сначала a · {r.srcA} · {score(r.goldA)}<pre>{esc(r.block_A)}</pre></aside><aside>Сначала b · {r.srcB} · {score(r.goldB)}<pre>{esc(r.block_B)}</pre></aside></div>
    <details><summary>Предыдущий блок и продолжения</summary><div><pre>{esc(r.contextA)}</pre><pre>{esc(r.contextB)}</pre></div></details></section>"""
body=''.join(card(r) for r in df.itertuples())
assert body.count('<section data-key')==745
page="""<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>H133 · Сравнение ветвей</title>
<style>body{margin:0 auto;padding:20px;max-width:1160px;font:16px/1.48 Segoe UI, sans-serif;background:#f0f5f8;color:#1b3446}h1{line-height:1.15}section,header{background:white;border-radius:12px;padding:22px;margin:12px 0}header{border-top:5px solid #177b74}strong{float:right;color:#5a7081}.s1,b{color:#027267}.s-1{color:#b03128}div{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#edf5f4;padding:12px;font:15px/1.5 Consolas,monospace}aside:nth-child(2) pre{background:#eef1fa}input,select,button{padding:9px;margin:4px 2px;background:#fff;border:1px solid #aebec6;color:inherit;border-radius:6px;font:inherit}summary,button{cursor:pointer}code{background:#edf5f4}summary{color:#136659}p{margin:8px 0 14px} @media(max-width:780px){div{grid-template-columns:1fr}strong{float:none;display:block}}</style>
<header><h1>H133 · Две ветви одной развилки</h1><p>Позиция a лидирует в K4/V4, b занимает второе место. Цветная оценка сравнивает ответ ветви b с ответом ветви a. Переходы токенов показаны в ветви, где соответствующая позиция отложена. Окно охватывает 128 токенов после блока.</p>
<nav><input id="query" placeholder="Номер строки или задача"><button id="reset">Сбросить</button></nav>
<footer><button id="back">←</button> <span id="count"></span> <button id="next">→</button></footer></header>"""+body+"""
<script>
const cards=[...document.querySelectorAll('section')], el=id=>document.getElementById(id);
const selectors=['Квантователь','Тип','Смена лидера','Ответ','Окно','Выбор BF16','Правки'].map((name,i)=>{
 const s=document.createElement('select');s.add(new Option(name,''));
 for(const v of new Set(cards.map(t=>t.dataset.key.split('|')[i])))s.add(new Option(v,v));
 s.onchange=()=>run(0);el('reset').before(s);return s});
let p=0;function run(page){
 const q=el('query').value.toLowerCase().trim().replace(/^#/,'');
 const selected=cards.filter(t=>(/^\\d+$/.test(q)?t.id==='r'+q:t.dataset.name.toLowerCase().includes(q))&&selectors.every((s,i)=>!s.value||s.value===t.dataset.key.split('|')[i]));
 p=Math.max(0,Math.min(page,Math.ceil(selected.length/12)-1));
 cards.forEach(t=>t.hidden=true);selected.slice(12*p,12*p+12).forEach(t=>t.hidden=false);
 el('count').textContent='Найдено '+selected.length+' из 745 · страница '+(p+1);el('back').disabled=!p;el('next').disabled=12*(p+1)>=selected.length;
}
el('back').onclick=()=>run(p-1);el('next').onclick=()=>run(p+1);el('query').oninput=()=>run(0);
el('reset').onclick=()=>{selectors.forEach(s=>s.value='');el('query').value='';run(0)};run(0);
</script></html>"""
(D/'H133_Cases.html').write_text(page,encoding='utf-8')
shutil.copyfile(D/'H133_Cases.html',(Path(sys.argv[1]) if len(sys.argv)>1 else P)/'H133_Cases.html')
