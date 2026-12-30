from core import *
from html import escape as h
style="""details{border-bottom:1px solid #d5e0e9;padding:.65rem 0}summary{cursor:pointer;font-weight:600;overflow-wrap:anywhere}
.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}.case{padding:10px 12px;background:#eff6f6;border-radius:4px;overflow-wrap:anywhere}.bad{background:#fff1e9}mark{background:#ffdf8d}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:15px/1.53 system-ui}input,select,button{padding:.52rem;font-size:1rem;margin:4px;border:1px solid #aaa;border-radius:5px}button{background:#105653;color:white;cursor:pointer}dialog{border:none;max-width:min(91vw,1000px);max-height:85vh}dialog form{position:sticky;top:0;background:white}dialog::backdrop{background:#0b2439aa} @media(max-width:700px){.grid{grid-template-columns:1fr}}"""
def show():
 es=load('token_ends.jsonl.gz')
 w=pd.read_csv('contrasts.csv.gz').merge(pd.read_csv('counterparts.csv'),on=['wrong','correct'],validate='many_to_one').merge(pd.read_csv('schedule_compare.csv'),on='key',validate='one_to_one').fillna('')
 a=pd.read_csv('anchors.csv').set_index('num')
 src=u.set_index('key')
 def span(s,x,y,n=170):
  return h(s[max(0,x-n):x])+'<mark>'+h(s[x:y])+'</mark>'+h(s[y:y+n])
 def diff(i,f):
  b=t[i].encode()
  p=es[i][f-1] if f else 0
  q=es[i][f] if f<len(es[i]) else p
  return h(b[max(0,p-110):p].decode(errors='ignore'))+'<mark>'+h(b[p:q].decode(errors='replace') or '[конец]')+'</mark>'+h(b[q:q+120].decode(errors='ignore'))
 out=['''<h2>Сравнение ветвей</h2><p>Введите номер задачи или ключ пары. Кнопки открывают полный текст с черновиком. Вверху выделено первое отличие в порядке чтения. Ниже показан отмеченный шаг. Для принятой ветви приводится проверенный вручную фрагмент, буквальное совпадение или подсказка поиска. Похожий текст сам по себе ничего не доказывает.</p>
 <input id="q" placeholder="Например, 2045"><select id="scope"><option value="main">Основные 157</option><option value="">Все 414</option><option value="other">Другие сравнения порядка</option><option value="forced">Контроль</option></select>
 <select id="quant"><option value="">Оба квантователя</option><option>QuMix</option><option>dLLM-KVQ</option></select>
 <select id="kind"><option value="">Все типы</option><option>Pure</option><option>Mixed</option></select><b id="total"></b>
 <dialog id="full"><form method="dialog"><button>Закрыть</button></form><pre id="doc"></pre></dialog>''']
 order=['2370','1409','3307','1083','4583','3279']
 w['sort']=w.key.map({x:i for i,x in enumerate(order)}).fillna(7)
 for r in w.sort_values(['sort','primary','uid'],ascending=[True,False,True]).itertuples():
  i,j=r.wrong,r.correct
  m=a.loc[i];f=r.first_diff
  mode='QuMix' if r.mode=='Q' else 'dLLM-KVQ'
  group='main' if r.primary else 'other' if r.family=='order' else 'forced'
  cat={'specific':'разобранный шаг','guess':'догадка','output':'перенос результата','grading':'оценивание','unresolved':'не установлено'}[r.status]
  ok,bad=(src.loc[r.key,'armB'],src.loc[r.key,'armA']) if r.right_won else (src.loc[r.key,'armA'],src.loc[r.key,'armB'])
  rel='в общем тексте до расхождения' if r.relative=='prefix' else f'через {r.lag_from_diff} блоков от первого отличия'
  phase='черновик' if r.phase=='draft' else 'ответ'
  out.append(f'<details data-scope="{group}" data-quant="{mode}" data-kind="{h(r.kind)}"><summary>№{h(r.key)} · {h(r.uid)} · {mode} · {h(r.kind)} · принята {ok} · {cat}</summary>')
  out.append(f'<p>Начало блока {r.block}, шаг {r.step}. Первое отличие на позиции {f}. Отметка {r.err_start}–{r.err} ({phase}), {rel}. Шаги раскрытия фрагмента {r.start_step}–{r.end_step}.</p>')
  out.append(f'<div class="grid"><div class="case bad"><b>{bad} · отклонена · текст {i}</b><pre>{diff(i,f)}</pre></div><div class="case"><b>{ok} · принята · текст {j}</b><pre>{diff(j,f)}</pre></div></div>')
  out.append(f'<p><strong>{h(m.assessment)}</strong></p><div class="grid"><div class="case bad"><b>Разбираемый фрагмент</b><pre>{span(t[i],m.char,m.stop)}</pre>')
  if m.second_char!=m.char:out.append(f'<b>Дополнительная отметка</b><pre>{span(t[i],m.second_char,m.second_stop,92)}</pre>')
  label={'none':'Сопоставимое место автоматически не найдено','review':'Сопоставление вручную','literal':'Буквальное совпадение без учёта пробелов и регистра','approx':'Подсказка по сходству фрагментов'}[r.match_type]
  out.append(f'</div><div class="case"><b>{label}</b><pre>{h(r.correct_context)}</pre></div></div><div class="grid">')
  for n,s in [(i,r.wrong_arithmetic),(j,r.correct_arithmetic)]:
   out.append(f'<div><pre>{h(t[n][-265:])}</pre>')
   if s:out.append(f'<p>Первое отмеченное арифметическое расхождение <b>{h(s)}</b></p>')
   out.append(f'<button onclick="readDoc({n})">Текст {n} целиком</button></div>')
  out.append('</div></details>')
 out.append('<script type="application/json" id="texts">'+js.dumps(t).decode().replace('<',r'\u003c')+'</script>')
 out.append('''<script>
 const el=k=>document.getElementById(k),texts=JSON.parse(el("texts").textContent);
 function readDoc(n){el("doc").textContent=texts[n];el("full").showModal();el("full").scrollTop=0}
 function filter(){let n=0;for(let d of document.querySelectorAll("details")){d.hidden=!(["scope","quant","kind"].every(k=>!el(k).value||d.dataset[k]===el(k).value)&&d.querySelector("summary").textContent.toLowerCase().includes(el("q").value.toLowerCase().trim()));if(!d.hidden)n++}el("total").textContent=" "+n}
 for(let k of ["scope","quant","kind","q"])el(k).oninput=filter;filter()
 </script>''')
 return ''.join(out)
