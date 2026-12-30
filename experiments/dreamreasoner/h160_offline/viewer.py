from html import escape as e
import pandas as pd
style="""
details{padding:10px 0;border-bottom:1px solid #d5e0e9} summary{font-weight:550;cursor:pointer}
summary:hover{color:#08685a}
code{background:#e8f4f3;padding:2px 6px;border-radius:4px;overflow-wrap:anywhere}
pre{white-space:pre-wrap;overflow-wrap:anywhere;font:14px/1.48 Consolas,monospace;background:#eff5f9;padding:12px}
section{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(345px,100%),1fr));gap:14px}
mark{background:#ffdf89}label{display:inline-block;margin:4px}select,input{font:inherit;max-width:100%;padding:5px;border:1px solid #9aafbd;border-radius:5px}form{background:#eef6fa;padding:10px}
@media print{form,details:not([open]){display:none}}
"""
def show():
 d=pd.read_csv('casebook.csv.gz',keep_default_na=False)
 cycles=pd.read_csv('cycle_examples.csv',keep_default_na=False).query('source=="events"')
 def q(x):return e(str(x))
 arr=['<h2>Проверка по отдельным развилкам</h2><p>105 пар с односторонним возвратом, 74 контроля при фиксированном порядке и 48 эпизодов перед циклом. В контролях первой показана свободная запись. Пять контролей с возвратом отмечены отдельно. Эпизоды могут относиться к тем же задачам.</p><form onsubmit="return false"><label>Поиск <input placeholder="ID, задача, текст"></label>']
 for title,opts in [('Тип',['Pure','Mixed']),('Модель',['QuMix','dLLM-KVQ']),('Сравнение',['Пара','Контроль','Перед циклом']),('Результат',['Исправление','Регрессия','Обе верны','Обе ошиблись','Нет оценки','Совпадение с циклом','Другой цикл'])]:
  arr.append('<label>'+title+' <select><option value="">Все</option>'+''.join('<option>'+k+'</option>' for k in opts)+'</select></label>')
 arr.append('<output></output></form>')
 def header(r,k,y,i,note):
  m={'K':'dLLM-KVQ','Q':'QuMix'}[r.mode]
  arr.append(f'<details data-m="{m}" data-k="{r.kind}" data-t="{k}" data-y="{y}"><summary>{q(i)} · {q(r.uid)} · {m} · {r.kind} · {k} · {y}{note}</summary>')
 def score(x):return {'0.0':'ошибка','1.0':'верно','0':'ошибка','1':'верно'}.get(str(x),'нет оценки')
 for r in d.sort_values(['controlled','returned','id'],ascending=[True,False,True]).itertuples():
  value=float(r.delta) if r.delta!='' else None
  y='Нет оценки' if value is None else 'Исправление' if value>0 else 'Регрессия' if value<0 else 'Обе верны' if score(r.score)=='верно' else 'Обе ошиблись'
  k='Контроль' if r.controlled else 'Пара'
  header(r,k,y,'№'+r.case,' · возврат' if r.returned and r.controlled else '')
  arr.append(f'<p>Позиция {r.pos} · <code>{q(repr(r.old))} → {q(repr(r.new))}</code> · совпало токенов {r.span} · при исходном значении {int(r.old_span)}</p>')
  if r.previous>=0:arr.append(f'Ранее в позиции {r.previous} · <code>{q(repr(r.phrase))}</code><pre>{q(r.first)}</pre>')
  arr.append('<section>')
  for t,x,end,s,p,cap in [('Свободная запись' if r.controlled else 'С возвратом',r.here,r.tail,r.score,r.period,r.cap),('Сохранение значения' if r.controlled else 'Другая ветвь',r.other,r.other_tail,r.other_score,r.other_period,r.other_cap)]:
   arr.append(f'<div><strong>{t} · {score(s)}</strong><pre>{q(x)}</pre>Конец · период {p}'+(' · лимит 24 576' if cap else '')+f'<pre>{q(end)}</pre></div>')
  arr.append('</section></details>')
 for r in cycles.sort_values('lag').itertuples():
  header(r,'Перед циклом','Совпадение с циклом' if r.motif else 'Другой цикл','Шаг '+str(r.n),'')
  arr.append(f'<p>Позиция {r.pos} · <code>{q(repr(r.old))} → {q(repr(r.new))}</code> · до начала повтора {r.lag} токенов</p>Ранее в позиции {r.previous}<pre>{q(r.prior)}</pre>После отсрочки<pre>{q(r.here)}</pre>Концевой повтор с периодом {r.period}<pre>{q(r.cycle)}</pre></details>')
 arr.append("""<script>
const f=document.querySelector('form'),[q,k,m,t,y]=f.elements,ds=[...document.querySelectorAll('details')];
function filterRows(){let n=0; for(const d of ds){
 const a=d.dataset; d.hidden=!!((k.value&&a.k!==k.value)||(m.value&&a.m!==m.value)||(y.value&&a.y!==y.value)||(t.value&&a.t!==t.value)||(q.value&&!d.textContent.toLowerCase().includes(q.value.toLowerCase().trim())));
 if(!d.hidden)n++
}f.querySelector('output').textContent=n+' / '+ds.length}
f.oninput=filterRows;filterRows()
</script>""")
 return ''.join(arr)
