from pathlib import Path
import csv,hashlib,zipfile
def rows(f):return list(csv.DictReader(open(f+'.csv')))
G=rows('groups');V=rows('verified')
assert len(V)==226 and sum(int(r['checks']) for r in V)==31138 and len(rows('replay_plan'))==659
def table(h,rs):
 return '<table><tr>'+''.join('<th>'+v+'</th>' for v in h.split('|'))+'</tr>'+''.join('<tr>'+''.join('<td>'+str(c)+'</td>' for c in r)+'</tr>' for r in rs)+'</table>'
def get(m='both',dim='all',group='all',p='H17',cat='all'):
 x,=[r for r in G if [r[k] for k in ('mode','dim','group','policy','category')]==[m,dim,group,p,cat]]
 return x
names='H17 A B C D E F'.split()
doc="""<!doctype html><html lang="ru"><meta charset="utf-8"><title>H76 · Ограничение коррекции по блокам</title><style>body{max-width:980px;margin:4% auto;padding:0 3%;color:#122e43;font:17px/1.5 Segoe UI,Arial}h2{color:#006963;margin-top:1.6em}table{width:100%;border-collapse:collapse;font-size:15px}th,td{text-align:right;padding:8px;border-bottom:1px solid #d5e0e5}th{background:#12304a;color:white}td:first-child,th:first-child{text-align:left}tr:nth-child(even){background:#eff7f5}section{border-left:4px solid teal;padding:10px 20px;background:#eff8f6}table{break-inside:avoid}</style>
<h1>H76 · Сколько раз стоит менять порядок раскрытия?</h1>
<section>Все шесть ограничений снизили чистый баланс совпадений с BF16. Одна проверка на блок экономит 38,0% локальных пересчётов при потере 34,6% баланса. Ограничение одной принятой заменой экономит 10,8% при потере 12,7%.</section>
<p>DreamReasoner-8B, K4/V4, 83 задачи AIME и 30 Omni-MATH, два квантователя, 226 трасс H35 и 31 138 спорных шагов. Лимит 24 576 токенов. Баланс равен числу исправленных выборов позиции минус число испорченных относительно BF16. Если обе позиции расходятся с BF16, вклад нулевой. Все оценки получены на сохранённых состояниях H17. После первого расхождения новые состояния неизвестны. Точность ответов и время работы требуют новых прогонов.</p>
<h2>Правила внутри блока из 32 позиций</h2>
<p>H17 проверяет каждый спорный шаг при одном выбранном токене, наличии конкурента, уверенности ≤0,60 и разрыве ≤0,02 после накопления 32 позиций. Замена требует отрыва нового лидера после пересчёта ≥0,010.</p>
<ul><li>A — только первая проверка.</li><li>B, C, D — прекращение проверок после одной, двух или трёх принятых замен соответственно.</li><li>E — после первой замены отрыв должен составлять ≥0,015. Число проверок сохраняется.</li><li>F — после первой замены проверяем только шаги, на которых уверенность лидера и средняя скорость раскрытия не выше, чем при первой замене. Скорость равна числу уже раскрытых позиций, делённому на число предыдущих шагов блока, на первом шаге равна нулю. После пропуска проверки правило снова оценивается на следующем спорном шаге.</li></ul>"""
for m,title in [('both','Оба квантователя'),('Q','QuMix'),('K','dLLM-KVQ')]:
 rr=[]
 for p in names:
  r=get(m,p=p)
  rr.append([p,r['run'],r['saved'],r['swaps'],r['fixed'],r['spoiled'],r['net'],f"{100*float(r['retained']):.1f}%",r['reuse'],r['replay']])
 doc+='<h2>'+title+'</h2>'+table('Метод|Проверки|Экономия|Замены|Испр.|Потери|Баланс|Осталось|Повторно используем|Новые',rr)
doc+='<h2>Баланс по типам замены</h2><p>Pure означает совпадение токенов BF16 и K4/V4 на обеих позициях замены. В Mixed меняется хотя бы один. Подтип задан исходной заменой H17 и не участвует в принятии решений.</p>'+table('Метод|QuMix Pure|QuMix Mixed|dLLM-KVQ Pure|dLLM-KVQ Mixed',[[p]+[get(m,p=p,cat=c)['net'] for m in 'QK' for c in ['Pure','Mixed']] for p in names])
for dim,title in [('length','Итоговая длина трассы H17'),('position','Смещение начала блока')]:
 doc+='<h2>'+title+'</h2><p>Чистый баланс по двум квантователям. K = 1 024 токена. По длине использована позиция последнего токена с отсчётом от нуля.</p>'+table('Диапазон|Трассы|Проверки|'+'|'.join(names),[[v,get(dim=dim,group=v)['traces'],get(dim=dim,group=v)['checks']]+[get(dim=dim,group=v,p=p)['net'] for p in names] for v in ['0-4K','4-8K','8-16K','16-24K']])
doc+='<h2>Первые и вторые 4 096 токенов одной генерации</h2><p>Только трассы длиной ≥8 192 с проверками в обоих интервалах. Каждая трасса имеет одинаковый вес. Показан баланс на 100 исходных проверок. Порядок строк соответствует вариантам H17, A–F.</p>'
doc+=table('Метод|Квантователь|Трассы|До 4К|4–8К|Разница|95% ДИ',[[r['policy'],'QuMix' if r['mode']=='Q' else 'dLLM-KVQ',r['n']]+[f"{float(r[k]):.2f}" for k in ['early','late','diff']]+[f"[{float(r['lo']):.2f}, {float(r['hi']):.2f}]"] for r in rows('paired_length') if r['cut']=='4096' and r['category']=='all' and r['scope']=='all'])
doc+="""<p>Рост итоговой длины связан с суммарным балансом H17. После нормировки на 100 проверок связь слаба и без терминальных циклов. Бутстрэп по задачам внутри каждого квантователя, 5 000 выборок, исследовательские интервалы без поправки на множественные сравнения. В summary.csv интервалы относятся к разности баланса с H17, в paired_length.csv — к разности позднего и раннего интервалов.</p>
<h2>Переиспользование</h2><p>Для каждого варианта заново проверена последовательность действий на всех шагах H17. При полном совпадении позиций можно взять исходный ответ при детерминированном декодировании и неизменном состоянии кэша после диагностического пересчёта. Метаданные проверок нужно обновить. 697 совпадений и 659 несовпадений из 1 356 сочетаний. Повторы между новыми вариантами не объединялись.</p>
<p>В архиве checks и traces содержат исходные данные для анализа. decisions хранит маски проверок и замен, reuse и replay_plan — решения о повторном использовании и первые расхождения. groups содержит разрезы по наборам, длине, позиции, циклам и типам. position, length_correlations и paired_length содержат диагностику длины. verified — сверка с h35.zip. Для воспроизведения из таблиц запустите run.py, затем length.py с NumPy и SciPy. Для независимой сверки verify.py нужен исходный h35.zip в Downloads. Q означает QuMix, K означает dLLM-KVQ.</p></html>"""
out=Path.home()/'Downloads'
Path('H76.html').write_text(doc,encoding='utf8')
with (out/'H76_Offline.html').open('xb') as f:f.write(doc.encode())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
fs=sorted(f for f in Path('.').iterdir() if f.is_file() and f.name!='SHA256.txt')
Path('SHA256.txt').write_text(''.join(sha(f)+'  '+f.name+'\n' for f in fs))
a=out/'H76_Offline.zip'
with zipfile.ZipFile(a,'x',zipfile.ZIP_DEFLATED) as z:
 for f in fs+[Path('SHA256.txt')]:z.write(f)
with zipfile.ZipFile(a) as z:
 assert z.testzip() is None
 for f in fs:assert hashlib.sha256(z.read(f.name)).hexdigest()==sha(f)
 print(len(z.namelist()),a.stat().st_size,sha(a))
