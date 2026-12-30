from html import escape
import pandas as pd
style="""details{margin:.5em 0;border:1px solid #cfdbe1;border-radius:8px;padding:12px}summary{cursor:pointer;font-weight:600}pre{white-space:pre-wrap;overflow-wrap:anywhere;padding:10px;background:#eff4f7;font-size:15px}pre.l{background:#e2f5ef}pre.r{background:#fff1dc}code{white-space:pre-wrap;color:#733318}a{color:#085a82}summary:hover{color:#056057}nav{background:#ecf4f3;padding:10px;position:sticky;top:0}input{font-size:16px;max-width:65%;padding:6px}"""
def tok(x):return '<code>'+escape(repr(x))+'</code>'
def val(x):return 'без оценки' if x=='' else 'верно' if float(x) else 'ошибка'
def show():
 nm={'K':'dLLM-KVQ','Q':'QuMix'}
 out=['''<h2>Карточки наблюдений</h2><nav><input id="find" placeholder="Например, omni/109 или Mixed"> <span id="count"></span> · <a href="#numbers">Арифметика</a> · <a href="#pairs">Пары</a></nav>
 <p>Фильтр ищет по содержимому всех карточек. В маске · обозначает неизвестную позицию. Индексы от 0 до 31. Оценка ответа относится ко всей ветви.</p>
 <h3 id="numbers">Видимое выражение до раскрытия</h3>''']
 o=pd.read_csv('cases.csv',keep_default_na=False,dtype=str)
 o['options']=pd.read_csv('dependence.csv',keep_default_na=False).alternatives
 for name,title in [('left','Сначала операнд'),('right','Сначала результат')]:
  u=o[o['first']==name]
  out.append(f'<h3>{title} · {len(u)}</h3>')
  for t in u.sort_values(['end','delta'],ascending=False).itertuples():
   tags='край' if t.end=='True' else 'раньше'
   lab=t.kind if t.kind!='unlabelled' else 'нет метки BF16'
   s=f'{t.prior} → {t.post}' if name=='left' else f'записано {t.prior}'
   out.append(f'<details><summary>{nm[t.mode]} · {escape(t.uid)} · {lab} · {tags} · {escape(t.pattern)} · {escape(s)}</summary><pre>{escape(t.visible)}</pre>')
   out.append(f'На шаге {t.n} в блоке со смещением {t.b} позиции L{t.L} и R{t.R} предлагают {tok(t.operand)} и {tok(t.prior)}. Уверенность {float(t.p_left):.3f} и {float(t.p):.3f}. По предложенному операнду результат {t.result}, ожидаемая цифра {t.truth}.')
   out.append(f'<p>Допустимые пары «операнд → цифра результата» с учётом видимого префикса <code>{escape(t.options)}</code>.</p>')
   if name=='left':out.append(f' После записи L прогноз R равен {tok(t.post)} с уверенностью {float(t.p2):.3f}.')
   out.append(f' В итоге записаны L {tok(t.operand_end)}, R {tok(t.written)}. Источник <code>{escape(t.key)}</code>.<pre class="l">{escape(t.final_text)}</pre>Следующие блоки<pre>{escape(t.next4)}</pre></details>')
 x=pd.read_csv('pairs.csv.gz',keep_default_na=False,low_memory=False)
 out.append('<h2 id="pairs">Альтернативные ветви</h2>')
 x['priority']=x.id.map({k:i for i,k in enumerate([2271,2208,4584,116,1627,3307,2766,2643])}).fillna(100)
 for title,sub in [('Конфликты на краю',x[x.conflict&x.end]),('Остальные конфликты',x[x.conflict&~x.end]),('Вспомогательные',x[~x.conflict])]:
  out.append(f'<h3>{title} · {len(sub)}</h3>')
  for t in sub.sort_values(['priority','digit','cue','id'],ascending=[True,False,False,True]).itertuples():
   l,r=(t.goldA,t.goldB) if t.A==t.L else (t.goldB,t.goldA)
   tags=('цифра ' if t.digit else '')+('маркер вывода ' if t.cue else '')+('строгая пара' if t.strict else '')
   out.append(f'<details id="p{t.id}"><summary>#{t.id} · {nm[t.mode]} · {escape(t.uid)} · {t.kind} · {t.L} и {t.R} · {tags}</summary><pre>{escape(t.visible)}</pre>')
   out.append(f'<p>Смещение {t.bl}, шаг {t.step}. L {tok(t.left_token)} ({t.pl:.3f}), R {tok(t.right_token)} ({t.pr:.3f}).</p>')
   out.append(f'<b>L первой</b> · R → {tok(t.Ldelayed)} · {val(l)}<pre class="l">{escape(t.Ltext)}</pre>')
   out.append(f'<b>R первой</b> · L → {tok(t.Rdelayed)} · {val(r)}<pre class="r">{escape(t.Rtext)}</pre></details>')
 out.append('''<script>const cards=Array.from(document.querySelectorAll("details"));const input=document.querySelector("#find");
 function update(){let n=0;let query=input.value.toLowerCase().trim().split(/\\s+/);for(const node of cards){const text=node.textContent.toLowerCase();node.hidden=!query.every(x=>text.includes(x));if(!node.hidden)n++}document.querySelector("#count").textContent=n+" / "+cards.length}
 input.addEventListener("input",update);update();</script>''')
 return ''.join(out)
