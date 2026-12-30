"""Standalone terminal-independent viewer. No user-provided HTML execution."""
from pathlib import Path
import orjson as js,pandas as pd,hashlib
D=Path(__file__).resolve().parent
t=pd.read_csv(D/'timing.csv',keep_default_na=False)
steps=pd.read_csv(D/'token_history.csv.gz')
f=D/'vocabulary.json'
if not f.exists():
    from tokenizers import Tokenizer
    p=D.parent/'h100_offline/tokenizer.json'
    assert hashlib.sha256(p.read_bytes()).hexdigest()=='b2f85729378b484c6e835481e4a21c887aa3e53139070d5efea962c2f9ab2866'
    z=Tokenizer.from_file(str(p))
    f.write_bytes(js.dumps({str(int(i)):z.decode([int(i)],skip_special_tokens=False) for i in sorted(steps.leader.unique())}))
v=js.loads(f.read_bytes())
lookup={}
for r in steps[steps.control==0].itertuples():
    lookup.setdefault((r.id,r.side),[]).append([r.time,int(r.leader),v[str(r.leader)],round(r.prob,5),r.edit])
items=[]
for r in t.itertuples():
    items.append(dict(id=r.id,row=str(r.row).split('.')[0],uid=r.uid,m=r.mode,k=r.kind,g=r.outcome,ref=r.ref,
                      main=r.main,wide=r.wide,exact=r.exact,src=r.source,local=r.local,free=r.free,
                      phase=r.timing,a=r.a_phase,b=r.b_phase,bl=r.bl,step=r.step,A=r.A,B=r.B,
                      goldA=r.goldA,goldB=r.goldB,pa=lookup[r.id,'a'],pb=lookup[r.id,'b']))
html="""<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>H135 · Токены от выбора до записи</title>
<style>
*{box-sizing:border-box}body{max-width:1180px;margin:auto;padding:20px;background:#eff4f7;color:#153248;font:16px/1.5 Segoe UI,Arial}h1{line-height:1.13}
nav{display:flex;flex-wrap:wrap;gap:7px;align-items:center}select,input,button{padding:9px;border:1px solid #aac2d0;border-radius:6px;max-width:100%;font:inherit}button{background:#16334c;color:white;cursor:pointer}button:disabled{opacity:.5}
article{background:white;border-radius:10px;padding:18px;margin:16px auto}h2{font-size:20px;margin-top:0;overflow-wrap:anywhere}
section{display:flex;flex-wrap:wrap;gap:5px;margin:6px 0 15px}span{background:#eff4f7;padding:8px;display:grid;min-width:85px;border-radius:5px;border:1px solid transparent;overflow-wrap:anywhere}
code{font:16px Consolas,monospace;white-space:pre-wrap}span.ch{background:#fff1df;color:#753207}span.w{border:2px solid #08786d}b{color:#00695b}strong{color:#9e3a18}#tot{font-weight:bold;margin:14px 0}label{display:flex;align-items:center;gap:5px}
</style><h1>H135 · Когда меняется прогноз</h1>
<p>Во время 0 выбирают первую позицию. В B открывают b и откладывают лидера a. В A открывают a и откладывают b. Оранжевый фон означает смену лидера с предыдущего шага, зелёная рамка — запись. В ячейке указаны шаг, токен, его вероятность и номер в словаре. Звёздочка означает дополнительное вмешательство после нулевого шага.</p>
<nav id="filters"></nav><div id="tot"></div><nav><button id="prev">Назад</button><button id="next">Дальше</button><button id="reset">Сброс</button></nav><main id="deck"></main>
<script>const rows=DATA;
const $=id=>document.getElementById(id),put=(p,t,v)=>{let e=document.createElement(t);e.textContent=v;p.appendChild(e);return e};
const when={late:'поздно',immediate:'сразу',stable:'без смены'},out={gain:'Исправление',loss:'Регрессия',tie:'Оценка та же',ungraded:'Нет оценки'},quant={K:'dLLM-KVQ',Q:'QuMix'};
let page=0,keys=[],view;
function select(k,opts){keys.push(k);let s=put($('filters'),'select','');s.id=k;for(const [v,t] of Object.entries(opts).sort(([a],[b])=>Number(b==='')-Number(a==='')))put(s,'option',t).value=v;s.value=k==='base'?'main':''}
select('base',{main:'Основная выборка',wide:'Расширенная выборка',all:'Все сравнения'});
select('m',{'':'Оба квантователя',...quant});select('k',{'':'Все типы',Pure:'Pure',Mixed:'Mixed',unknown:'Тип неизвестен'});
select('g',{'':'Все исходы',...out});for(const [k,n] of [['phase','Первое изменение'],['a','В B отложена a'],['b','В A отложена b']])select(k,{'':n,...Object.fromEntries(Object.entries(when).map(([z,v])=>[z,n+' · '+v]))});
select('exact',{'':'Любая предыстория','1':'Совпала предыстория','0':'Нет подтверждения'});
let f=put($('filters'),'input','');f.placeholder='Задача, ID или #H134';
function render(){
view=rows.filter(r=>keys.every(k=>k==='base'?$(k).value==='all'||r[$(k).value]:!$(k).value||String(r[k])===$(k).value)
&&(!f.value||r.uid.toLowerCase().includes(f.value.toLowerCase())||String(r.id)===f.value||('#'+r.row===f.value&&r.row)));
if(page*12>=view.length)page=0;let a=page*12;$('tot').textContent='Найдено '+view.length+'  ·  исправлений '+view.filter(r=>r.g==='gain').length+'  ·  регрессий '+view.filter(r=>r.g==='loss').length+'  ·  страница '+(page+1)+' из '+Math.max(1,Math.ceil(view.length/12));
$('prev').disabled=!page;$('next').disabled=a+12>=view.length;
$('deck').replaceChildren();for(const r of view.slice(a,a+12)){
let c=put($('deck'),'article','');put(c,'h2',quant[r.m]+' · '+r.k+' · '+r.uid+' · ID '+r.id+(r.row?' · H134 #'+r.row:''));
put(c,r.g==='loss'?'strong':'b',out[r.g]+' · '+r.src+' · начало блока '+r.bl+' · шаг '+r.step+' · BF16 '+r.ref);
put(c,'p',(r.exact?'Предыстория совпала':'Полное совпадение предыстории не подтверждено')+' · '+(r.local?'блок изменился':'тот же блок')+' · '+(r.free<0?'ещё правка внутри блока':r.free===99999?'дальнейших правок нет':'до следующего блока с правкой '+r.free+' токенов'));
for(const k of ['a','b']){let arm=k==='a'?'B':'A';put(c,'div','Ветвь '+arm+' · отложена '+k+' ('+r[k.toUpperCase()]+') · '+when[r[k]]+' · оценка '+(String(r['gold'+arm]).split('.')[0]||'—'));
let u=put(c,'section',''),seq=r['p'+k];for(const [i,t,v,p,e] of seq){let el=put(u,'span','');el.className=(i&&t!==seq[i-1][1]?'ch ':'')+(i===seq.length-1?'w':'');put(el,'div','+'+i+(i&&e?' *':''));put(el,'code',JSON.stringify(v));put(el,'div',p.toFixed(3)+' · '+t)}}}}
$('filters').oninput=()=>{page=0;render()};$('reset').onclick=()=>{for(const k of keys)$(k).selectedIndex=0;f.value='';page=0;render()};
$('next').onclick=()=>{page++;render()};$('prev').onclick=()=>{page--;render()};render();
</script></html>"""
(D/'H135_Cases.html').write_text(html.replace('=DATA;','='+js.dumps(items).decode().replace('<',r'\u003c')+';'),encoding='utf-8')
print('Rendered',len(items),'rows',len(v),'token labels')
