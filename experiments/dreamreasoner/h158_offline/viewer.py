from html import escape as e
import gzip,csv
style="""
details{border-bottom:1px solid #d5e0e9;padding:.6em 0}
summary{cursor:pointer;font-weight:600;line-height:1.55}
summary:hover{color:#08786d}
details p{overflow-wrap:anywhere}
pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f1f6fa;font:14px/1.53 Consolas,monospace;padding:1em}
section{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(345px,100%),1fr));gap:14px}
input,select{border:1px solid #aebfca;border-radius:4px;padding:.5em;max-width:95%;font:inherit;margin:4px 4px 4px 0}
aside{background:#e2f5ef;padding:14px}
@media print{form{display:none}details:not([open]){display:none}}
"""
def show():
 opts={'fix':'Исправление','loss':'Регрессия','pass':'Обе верны','fail':'Обе ошиблись','review':'Спорная оценка','unknown':'Нет оценки пары'}
 view=['<h2>Проверка по отдельным парам</h2><p>В каждой карточке приведены начало от исследуемого блока и конец двух решений. В коротких записях отрывки могут перекрываться. Координата фрагмента отсчитана в токенах от начала генерации. Для 30 расхождений добавлен разбор.</p><form onsubmit="return false"><input aria-label="Поиск" placeholder="ID, задача, текст…"><select aria-label="Исход"><option value="">Все исходы</option>'+''.join(f'<option value="{k}">{v}</option>' for k,v in opts.items())+'</select><select aria-label="Тип"><option value="">Pure и Mixed</option><option>Pure</option><option>Mixed</option></select><select aria-label="Квантователь"><option value="">Оба квантователя</option><option>QuMix</option><option>dLLM-KVQ</option></select> <output>190 пар</output></form>']
 with gzip.open('details.csv.gz','rt',encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
 for row in sorted(rows,key=lambda a:(list(opts).index(a['outcome']),int(a['id']))):
  r={k:e(v) for k,v in row.items()}
  name={'K':'dLLM-KVQ','Q':'QuMix'}[r['mode']]
  out=r['outcome']
  view.append(f"""<details data-out="{out}" data-kind="{r['kind']}" data-mode="{name}"><summary>#{r['id']} · {r['uid']} · {name} · {r['kind']} · {opts[out]}</summary><p>Начало блока {r['bl']} · строгая пара {'да' if r['strict']=='True' else 'нет'}</p>""")
  if r['note']:
   view.append(f"""<aside>{r['note']}<p>Фрагмент ветви {r['failed']} · токен {r['token']} · сдвиг на {r['blocks_after']} блоков</p><pre>{r['excerpt']}</pre></aside>""")
  view.append('<section>')
  for a,title in [('A','Выбор позиции K4/V4'),('B','Выбор позиции BF16')]:
   v=r[a+'box'] or r[a+'answer'] or '—'
   view.append(f"""<div><strong>{a} · {title}</strong><p>{r[a+'length']} токенов · период в конце {r[a+'period'] or '0'}</p><p>Ответ {v}</p><pre>{r[a+'start']}</pre>Конец<pre>{r[a+'end']}</pre></div>""")
  view.append('</section></details>')
 view.append("""<script>
const f=document.querySelector('form'),[q,o,k,m]=f.elements;
f.oninput=()=>{let n=0; for(const d of document.querySelectorAll('details')){
 const a=d.dataset; d.hidden=!!((o.value&&a.out!==o.value)||(k.value&&a.kind!==k.value)||(m.value&&a.mode!==m.value)||!d.textContent.toLowerCase().includes(q.value.toLowerCase().trim())); if(!d.hidden)n++;
}f.querySelector('output').textContent=n+' / 190'};
</script>""")
 return ''.join(view)
