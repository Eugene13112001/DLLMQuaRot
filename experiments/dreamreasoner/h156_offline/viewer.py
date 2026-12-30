from html import escape
import csv
style='summary{cursor:pointer;padding:9px;color:#045950}details{border-bottom:1px solid #e1eaef}details table{white-space:nowrap}code{overflow-wrap:anywhere}'
def show():
 with open('examples.csv',encoding='utf-8') as f:rows=list(csv.DictReader(f))
 assert len(rows)==366
 out=['<h2>Все 366 наблюдений</h2><p>Точка · обозначает скрытую цифру. Столбец «После L» заполняется только при раскрытии L первой. Повторы отмечены звёздочкой у номера.</p>']
 for uid in sorted({r['uid'] for r in rows}):
  group=[r for r in rows if r['uid']==uid]
  out.append(f'<details><summary>{escape(uid)} · {len(group)}</summary><table><tr>'+''.join('<th>'+v+'</th>' for v in ['№','Метод','Выражение','L','R','Нужно R','После L','Зависит'])+'</tr>')
  for r in group:
   v=[r['row']+('*' if r['representative']=='False' else ''),'QuMix' if r['mode']=='Q' else 'dLLM-KVQ',r['pattern'],r['left_proposal'],r['right_proposal'],r['computed_right'],r['post_if_left'] or '—','да' if r['dependent']=='1' else 'нет']
   out.append('<tr>'+''.join('<td>'+escape(s)+'</td>' for s in v)+'</tr>')
  out.append('</table></details>')
 assert len(out)==447
 return ''.join(out)
