from html import escape
import csv,gzip
style="""section{padding:16px;background:#edf5f5}summary{cursor:pointer;padding:9px 5px}details{border-bottom:1px solid #d5e0e9}details div{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(345px,100%),1fr));gap:15px}pre{white-space:pre-wrap;overflow-wrap:anywhere;padding:12px;background:#eff4f8;line-height:1.55;border-left:3px solid #597799}input,select{margin:4px;padding:8px;font-size:15px;max-width:95%}#total{font-weight:bold}code{overflow-wrap:anywhere} @media print{section,details:not([open]){display:none}}"""
def show():
 with gzip.open('pairs.csv.gz','rt',encoding='utf-8',newline='') as f:rows=list(csv.DictReader(f))
 with open('review.csv',encoding='utf-8',newline='') as f:notes={r['id']:r['note'] for r in csv.DictReader(f)}
 with gzip.open('predictions.csv.gz','rt',encoding='utf-8',newline='') as f:pred={r['id']:r for r in csv.DictReader(f) if r['route'].startswith('quant_') and r['model']=='combined'}
 assert len(pred)==len(rows)==718 and len(notes)==60
 types={'only_L':'Изменилась L','only_R':'Изменилась R','neither':'Обе стабильны','both':'Обе изменились'}
 out=['<h2>Проверить отдельные пары</h2><p>Показаны исходные кандидаты K4/V4 и два продолжения текущего блока. Если оценки нет или она спорна, победитель не указан. Прогноз относится к переносу с другого квантователя. Баллы не калиброваны как вероятности.</p><section><input id="query" placeholder="ID, задача, слово" aria-label="Поиск">']
 for k,items in [('mode',['Квантователь','QuMix','dLLM-KVQ']),('kind',['Тип','Pure','Mixed']),('domain',['Домен','Math','LCB']),('side',['Через шаг',*types.values()]),('outcome',['Ответ','Выиграла L','Выиграла R','Равны','Нет оценки','Спорно'])]:
  out.append('<select aria-label="'+items[0]+'" data-key="'+k+'"><option value="">'+items[0]+'</option>'+''.join('<option>'+it+'</option>' for it in items[1:])+'</select>')
 out.append('<p id="total"></p></section>')
 for r in sorted(rows,key=lambda a:(a['id'] not in notes,int(a['id']))):
  i=r['id'];q='QuMix' if r['mode']=='Q' else 'dLLM-KVQ';status=types[r['pair_type']]
  outcome='Спорно' if r['review']=='1' else 'Нет оценки' if not r['clean_gain'] else {'1':'Выиграла L','0':'Равны','-1':'Выиграла R'}[str(int(float(r['clean_gain'])))]
  line=f"#{i} · {r['uid']} · {q} · {r['kind']} · {status} · {outcome}"
  out.append(f'<details data-mode="{q}" data-kind="{r["kind"]}" data-domain="{r["domain"]}" data-side="{status}" data-outcome="{outcome}"><summary>{escape(line)}</summary>')
  out.append('<pre>'+escape(r['prefix']+' | '+r['visible'])+'</pre><div>')
  for s in 'LR':
   a=pred[i][s+'early']
   info=f"{s} [{r[s]}] {r['left' if s=='L' else 'right']!r} · p = {float(r['pt'+s]):.3f} · риск при отсрочке {float(a):.3f}"
   out.append('<section><strong>'+escape(info)+'</strong><p>Если открыть '+s+' первой</p><pre>'+escape(r[s+'text'])+'</pre></section>')
  out.append('</div><p>Отличий в следующем блоке из 32 позиций — '+r['dist1']+'. Строгая пара — '+('да' if r['strict']=='True' else 'нет')+'. '+escape(notes.get(i,''))+'</p></details>')
 out.append("""<script>const boxes=[...document.querySelectorAll('details')],filters=[...document.querySelectorAll('select')],q=document.querySelector('#query');function update(){let n=0;for(let b of boxes){b.hidden=!b.textContent.toLowerCase().includes(q.value.trim().toLowerCase())||filters.some(f=>f.value&&f.value!==b.dataset[f.dataset.key]);n+=!b.hidden}document.querySelector('#total').textContent='Отобрано '+n+' из '+boxes.length}document.addEventListener('input',update);update()</script>""")
 return ''.join(out)
