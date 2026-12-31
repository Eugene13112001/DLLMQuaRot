from html import escape as esc

def render(rows,agg,markers,texts,tests):
    names=dict(revision='Пересмотр вывода',trial='Проверка варианта',audit='Подтверждение',
               other='Пересмотр не найден',fragile='Есть оговорка',grading='Проблема оценки')
    causes=dict(rule='Правило или посылка',scope='Состав случаев',value='Значение',guess='Догадка',
                output='Перенос результата',grading='Оценка',unresolved='Неясно')
    def select(k,title,opts):
        return '<select aria-label="'+title+'" id="'+k+'"><option value="">'+title+'</option>'+''.join(
            f'<option value="{key}">{text}</option>' for key,text in opts.items())+'</select>'
    html=['''<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>H164 · Как ошибка закрепляется в решении</title>
<style>
*{box-sizing:border-box}body{max-width:1180px;margin:auto;padding:3vw;background:#f6f5f0;color:#142d37;font:17px/1.53 system-ui}
h1{font-size:clamp(29px,4vw,47px);max-width:920px;line-height:1.13;margin:14px 0}
h2{font-size:24px;margin-bottom:8px}h3{margin:0 0 8px}p{margin:8px 0 16px}
strong,a,b{color:#006d65}header{max-width:930px}nav{display:flex;flex-wrap:wrap;gap:8px;padding:12px 0}
select,input{font:inherit;color:inherit;font-size:15px;padding:10px;border:1px solid #aac3bf;border-radius:6px;max-width:100%}
details{border-top:1px solid #b2c5c6}summary{cursor:pointer;padding:14px 5px}
.case>summary{display:grid;grid-template-columns:1.15fr 1fr 1.1fr;gap:10px;align-items:center}
summary:hover{background:#e8eeea}.case[open]{background:#fff;margin:12px 0;padding:14px}
.two{display:grid;grid-template-columns:1fr 1fr;gap:15px}section{min-width:0;padding:16px;background:#eef6f2}
section:first-child{background:#faf1ea}section:first-child h3{color:#8e4518}
pre,blockquote{font:15px/1.55 ui-monospace,monospace;white-space:pre-wrap;overflow-wrap:anywhere;max-height:54vh;overflow:auto}
blockquote{background:#fff9;padding:12px;margin:9px 0}mark{background:#ffdf86;color:#241e07}
table{width:100%;border-collapse:collapse;font-size:16px}td,th{padding:9px 8px;text-align:right;border-bottom:1px solid #b2c5c6}
td:first-child,th:first-child{text-align:left}.scroll{overflow:auto}#count{font-weight:bold;margin:10px 0}
@media(max-width:750px){.two,.case>summary{grid-template-columns:1fr}.case>summary{gap:2px}}
</style><header><b>H164 &nbsp; / &nbsp; DreamReasoner · K4/V4</b>
<h1>Как ошибка закрепляется в решении</h1>
<p>77 пар текстов · 50 задач · 157 сравнений со сменой оценки</p>
<p>В трёх принятых текстах модель уже сделала тот же ошибочный вывод, затем проверила его и изменила расчёт. В остальных случаях важно различать проверку пробного варианта, другой ход решения и ошибку вывода ответа.</p>
<p><a href="#p195-197">Лишний корень</a> · <a href="#p162-163">18 или 54</a> · <a href="#p118-120">Проверка формулы</a> · <a href="#p213-214">Забытый контрпример</a> · <a href="#p81-84">Правильные слагаемые</a></p></header>
<div class="scroll"><table><tr><th>Срез</th><th>Пар</th><th>Пересмотр</th><th>Пробная версия</th><th>Правило</th><th>Значение</th><th>Состав случаев</th></tr>''']
    for r in agg:
        if (r['mode']=='All')!=(r['kind']=='All') or r['kind'] not in ['Pure','Mixed','All']:continue
        label='Все' if r['mode']=='All' else r['mode']+' '+r['kind']
        html.append('<tr><td>'+label+'</td>'+''.join(f'<td>{r[k]}</td>' for k in
            ('pairs','route_revision','route_trial','fate_rule','fate_value','fate_scope'))+'</tr>')
    html+=['''</table></div><p>Первые две категории относятся к принятому тексту. Последние три описывают место сбоя в отклонённом. Шесть пар входят в оба типа. Pure означает совпадение обеих исходных оценок токенов с BF16, Mixed — расхождение хотя бы одной.</p>
<details><summary>Как читать результаты и пересчёты</summary>
<p>Принятый ответ мог содержать ошибки в доказательстве. Метки выставлены при известном исходе. Для пересмотра требуются исходный вывод, проверка и замена. Один принятый текст встречается в двух таких парах. В 155 из 157 наблюдений были и дальнейшие вмешательства.</p>
<p>В 32 из 35 отобранных отклонённых текстов подстановка поправки в формулу дала принятое число. Это арифметическая проверка с известным ответом. Реакция модели на изменение не измерялась. Позиции в тексте отсчитываются от нуля. Подсветка показывает найденные фрагменты, её отсутствие не исключает других проверок.</p></details>
<h2>Разбор по парам</h2><nav>''',
    select('mode','Оба квантователя',{'QuMix':'QuMix','dLLM-KVQ':'dLLM-KVQ'}),
    select('kind','Все типы',{'Pure':'Pure','Mixed':'Mixed','Mixed+Pure':'Пересечение','Pure-only':'Только Pure','Mixed-only':'Только Mixed'}),
    select('route','Принятая ветвь',names),select('cause','Отклонённая ветвь',causes),
    '<input aria-label="Поиск" id="search" placeholder="Задача, пара, ID"><button id="reset">Сбросить</button></nav><div id="count"></div>']
    def panel(n,head,body,pair):
        text=texts[n]
        mm=sorted([m for m in markers if m['pair']==pair and m['text']==n],key=lambda m:m['start'])
        parts=[]
        prev=0
        for m in mm:
            if m['start']<prev:continue
            parts.extend([esc(text[prev:m['start']]),'<mark>'+esc(m['excerpt'])+'</mark>'])
            prev=m['end']
        parts.append(esc(text[prev:]))
        return f'<section><h3>{head} · {n}</h3>'+body+'<blockquote>'+esc(text[-310:])+'</blockquote><details><summary>Полный текст ветви</summary><pre>'+''.join(parts)+'</pre></details></section>'
    for r in sorted(rows,key=lambda x:list(names).index(x['route'])):
        i,j=r['wrong'],r['correct']
        k=r['pair']
        html.append(f'''<details class="case" id="p{k}" data-mode="{r['quantizer']}" data-kind="{r['kinds']}" data-route="{r['route']}" data-cause="{r['fate']}" data-search="{r['task']} {k} {r['event_ids']}">
        <summary><b>＋ {esc(r['task'])} · {k}</b><span>{r['quantizer']} · {r['kinds']}</span><span>{names[r['route']]}</span></summary>
        <p>События {r['event_ids']} · Первое различие в токене {r['first_diff']} · Фрагмент H161 в токенах {r['err_start']}–{r['err_end']}</p><div class="two">''')
        html.append(panel(i,'Отклонённая',f'<b>{causes[r["fate"]]}</b><p>'+esc(r['assessment'])+'</p><p>'+esc(r['why'])+'</p>',k))
        html.append(panel(j,'Принятая','<b>'+names[r['route']]+'</b><p>'+esc(r['how'])+'</p>',k))
        html.append('</div>')
        if i in tests:
            q=tests[i]
            html.append(f'''<p><b>Пересчёт формулы</b> · {esc(q['operation'])}<br>Было {q['original']} → после подстановки {q['substituted']} · Принято {q['accepted']}. {esc(q['limitation'])}</p>''')
        html.append('</details>')
    html.append('''<script>
const items=[...document.querySelectorAll('.case')],controls=[...document.querySelectorAll('nav select,nav input')];
function filter(){
 let n=0; for(const item of items){
 item.hidden=!controls.every(el=>{let v=el.value.toLowerCase().trim(),s=item.dataset[el.id].toLowerCase();
 return !v||(el.id==='search'?s.includes(v):el.id==='kind'&&!v.endsWith('-only')?s.includes(v):s===v.replace('-only',''))});
 if(!item.hidden)n++} document.getElementById('count').textContent='Показано '+n+' из 77 пар'}
function clearAll(){controls.forEach(el=>el.value='');filter()}
controls.forEach(el=>el.addEventListener('input',filter));document.getElementById('reset').onclick=clearAll;
function jump(){let item=document.getElementById(location.hash.slice(1));if(item&&item.classList.contains('case')){clearAll();item.open=true;item.scrollIntoView()}}
window.addEventListener('hashchange',jump);document.querySelectorAll('header a').forEach(el=>el.onclick=()=>setTimeout(jump,0));filter();jump();
</script></html>''')
    return ''.join(html)
