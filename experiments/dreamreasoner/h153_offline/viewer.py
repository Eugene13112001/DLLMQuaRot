from pathlib import Path
import orjson,gzip,csv,html
def show():
 def read(k):
  with open(k,encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
 def esc(s):return html.escape(str(s))
 def token(s):return esc(s.replace(' ','·').replace('\n','↵'))
 w={(r['id'],r['arm']):r for r in map(orjson.loads,gzip.open('continuations.jsonl.gz'))}
 losses={r['case']:r for r in read('losses.csv')}
 groups={'loss':'Потери','gain':'Исправления','kept':'Оба ответа верны','failed':'Оба ответа не приняты'}
 c=read('controls.csv')
 result=['<section id="cases"><h2>7. Проверка по каждой ветви</h2><p>Откройте строку для сравнения. Точка внутри токена обозначает пробел, стрелка вниз-влево — перенос строки. В карточке показаны исходная подсказка перед первой сменой прогноза и фрагменты обеих ветвей.</p>']
 result.append('<nav>'+''.join(f'<a href="#{k}">{v}</a> ' for k,v in groups.items())+'</nav>')
 for group,title in groups.items():
  g=[r for r in c if r['group']==group]
  result.append(f'<h3 id="{group}">{title} · {len(g)}</h3>')
  for r in sorted(g,key=lambda x:(x['kind'],x['mode'],x['id'])):
   i=int(r['id']);case=r['case'];left=r['right_context']=='1'
   q='QuMix' if r['mode']=='Q' else 'dLLM-KVQ'
   result.append(f'<details id="c{case}" class="{group}"><summary>{esc(r["uid"])} · {q} · {r["kind"]} · <code>{token(r["old_text"])} → {token(r["new_text"])}</code> · {case}</summary>')
   result.append(f'<p>Блок с позиции {r["bl"]}, шаг {r["step"]}. Сначала открыта позиция {r["other"]}, затем {r["pos"]} через {r["wait"]} шагов. Всего добавлено токенов до записи — {r["context_n"]}. В остальных позициях блока различий между вариантами — {r["others"]}.</p>')
   if int(r['first']):result.append(f'<p>Первая смена на шаге +{r["first"]} после записи <code>{esc(r["cue"])}</code>.</p>')
   result.append('<div class="pair">')
   for k,label,prefix in [(r['forced'],'Сохранение','f'),(r['arm'],'Пересмотр','n')]:
    piece=w[i,k];name=r[prefix+'_prediction'] or r[prefix+'_reason']
    ok=int(r['forced_ok' if prefix=='f' else 'natural_ok'])
    text=piece['text'];val=r['old_text' if prefix=='f' else 'new_text']
    result.append(f'<div><b>{"Верно" if ok else "Не зачтено"} · {label} · {esc(name)}</b><pre>{esc(piece["before"])}<mark>{esc(val)}</mark>{esc(piece["after"])}{esc(text[len(piece["before"]+val+piece["after"]):][:90])}</pre><pre>…{esc(text[-390:])}</pre></div>')
   result.append('</div>')
   if case in losses:
    a=losses[case]
    result.append(f'<p><strong>{esc(a["note"])}</strong></p><p>Свидетельство в продолжении, блок +{a["block_offset"]}</p><pre>{esc(a["excerpt"])}</pre>')
   result.append('</details>')
 return ''.join(result)+'</section>'
style="""nav{display:flex;flex-wrap:wrap;gap:12px}a{color:#075b62}details{border-left:4px solid #879baa;background:#f4f7f9;padding:12px;margin:9px 0}.loss{border-color:#b84b29}.gain{border-color:#09776c}summary{cursor:pointer;font-weight:600;overflow-wrap:anywhere}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:14px/1.5 Consolas,monospace;background:white;padding:10px}mark{background:#ffdf8f}.pair{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:15px}article .pair>div{overflow-wrap:anywhere}code{color:#71411a}@media(max-width:720px){.pair{grid-template-columns:1fr}summary{font-size:14px}}"""
