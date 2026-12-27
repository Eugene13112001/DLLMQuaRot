import csv
rows=list(csv.DictReader(open('metrics.csv')))
with open('README.md','a',encoding='utf8') as out:
 def emit(x):print(x,file=out)
 for part in ('oof','val','all'):
  emit('\n## Gate '+part+'\n')
  emit('| Обучение → тест | Модель | Верных выборов | Pure исправлено | Mixed исправлено | Потери | Баланс | Среднее п.п. [95% ДИ] |')
  emit('|---|---|---|---|---|---|---|---|')
  for r in rows:
   if r['part']==part and r['group']=='gate':
    emit('| {source} → {target} | {model} | {correct}/{n} | {pure_fixed}/{pure} | {mixed_fixed}/{mixed} | {lost} | {net} | '.format(**r)+'%.2f [%.2f, %.2f] |'%tuple(float(r[x]) for x in ('macro_pp','lo','hi')))
