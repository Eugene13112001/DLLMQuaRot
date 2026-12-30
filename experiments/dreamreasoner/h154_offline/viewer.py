from html import escape
import pandas as pd
style="""details{margin:.65em 0;border:1px solid #cfdbe1;border-radius:8px;padding:12px}summary{cursor:pointer;font-weight:600}pre{white-space:pre-wrap;overflow-wrap:anywhere;padding:10px;background:#eff4f7;font-size:15px}pre.l{background:#e2f5ef}pre.r{background:#fff1dc}code{white-space:pre-wrap;color:#733318}a{color:#085a82}summary:hover{color:#056057}"""
def tok(x):return '<code>'+escape(repr(x))+'</code>'
def val(x):return ['ошибка','верно'][int(x)] if x in (0,1) else 'без оценки'
def show():
 s=pd.read_csv('paired_scored.csv.gz',keep_default_na=False,low_memory=False)
 s=s.merge(pd.read_csv('spill.csv.gz')[['id','rest','Ledits','Redits','Lpostp','Rpostp']],on='id',validate='1:1').copy()
 a=pd.read_csv('numeric.csv.gz',keep_default_na=False,low_memory=False)
 nm={'K':'dLLM-KVQ','Q':'QuMix'}
 out=['<h2>Пары до и после выбора</h2><p>Метка [L] обозначает левую позицию, [R] правую. Точкой · отмечены другие маски. Зелёный блок открывает L первой, оранжевый открывает R первой. Оценка относится ко всей ветви. Для поиска по номеру используйте Ctrl+F.</p>']
 order=[300,2271,2208,521,4583,78,289,4592,1952,537,1141]
 s['priority']=s.id.map({k:i for i,k in enumerate(order)}).fillna(100)
 for title,sub in [('Конфликты в последних восьми позициях',s[s.conflict&(s.R>=24)]),('Другие конфликты',s[s.conflict&(s.R<24)]),('Вспомогательные пары',s[~s.conflict])]:
  out.append(f'<h3>{title} · {len(sub)}</h3>')
  for t in sub.sort_values(['priority','id']).itertuples():
   l,r=(t.goldA,t.goldB) if t.A==t.L else (t.goldB,t.goldA)
   l,r=[float(x) if x!='' else None for x in [l,r]]
   cond='меняются обе' if t.Lflip and t.Rflip else 'меняется L' if t.Lflip else 'меняется R' if t.Rflip else 'обе сохраняются'
   out.append(f'<details id="p{t.id}"><summary>#{t.id} · {nm[t.mode]} · {escape(t.uid)} · {t.kind} · {t.L} и {t.R} · {cond}</summary>')
   out.append(f'<p>Блок {t.bl}, шаг {t.step}. K4/V4 выбирает {t.A}. Строгий фильтр {int(t.strict)}, без дальнейших правок {int(t.no_follow)}.</p><pre>{escape(t.visible)}</pre>')
   out.append(f'<p>L {tok(t.left)} ({t.ptL:.3f}), R {tok(t.right)} ({t.ptR:.3f}). Разность оценок риска L−R при переносе по базовым признакам {t.transfer_basic_changed_L-t.transfer_basic_changed_R:+.3f}, с геометрией {t.transfer_combined_changed_L-t.transfer_combined_changed_R:+.3f}, по векторам четырёх слоёв {t.paired_all_changed_L-t.paired_all_changed_R:+.3f}. Плюс означает больший риск изменения L при ожидании.</p>')
   out.append(f'<b>L первой</b> · других смен на следующем шаге {t.Ledits} из {t.rest} · R через {t.Rwait} шаг. → {tok(t.right_after)} · {val(l)}<pre class="l">{escape(t.Ltext)}</pre>')
   out.append(f'<b>R первой</b> · других смен на следующем шаге {t.Redits} из {t.rest} · L через {t.Lwait} шаг. → {tok(t.left_after)} · {val(r)}<pre class="r">{escape(t.Rtext)}</pre></details>')
 z=a[(a.R>=24)&(a.lhs_open==1)]
 out.append(f'<h2>Цифра справа от видимого равенства · {len(z)} наблюдений</h2><p>В этом разделе показан один наблюдаемый порядок. Знак равенства может относиться к другой строке.</p>')
 for i,t in enumerate(z.itertuples(),1):
  out.append(f'<details><summary>Н{i} · {escape(t.uid)} · {nm[t.mode]} · {t.kind} · {t.L} и {t.R}</summary><pre>{escape(t.visible)}</pre>L {tok(t.left)} → {tok(t.writtenL)}, R {tok(t.right)} → {tok(t.writtenR)}. Первой открыта {"R" if t.right_first else "L"}.<pre>{escape(t.text)}</pre></details>')
 return ''.join(out)
