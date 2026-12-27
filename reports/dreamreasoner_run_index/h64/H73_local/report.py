import csv,html,hashlib,zipfile,shutil,sys
from pathlib import Path
def read(n):
 with open(n+'.csv') as h:return list(csv.DictReader(h))
A=read('avg_scores');B=read('avg_select')
def key(r):return tuple(r[k] for k in ['run','source','target','model'])
q={'Q':'QuMix','K':'dLLM-KVQ','both':'Оба'}
V={key(r):r for r in A if r['group']=='gate'}
W={key(r)+(r['policy'],):r for r in B if r['group']=='gate'}
T={key(r)+(r['policy'],):r for r in read('task_tests')}
assert len(V)==144 and len(W)==len(T)==864
C='ABCDEF'
R={'oof':'Проверка по пяти группам задач','main':'Три задачи валидации','code':'Код → математика','math':'Математика → код'}
def fmt(x,n=3):return f'{float(x):.{n}f}'.replace('.',',')
p=['''<!doctype html><html lang="ru"><meta charset="utf-8"><title>H73 · Проверка порядка раскрытия</title><style>body{background:#f4f6f7;color:#152e43;font:16px/1.5 Segoe UI,Arial;margin:auto;max-width:1080px;padding:24px}section{background:white;border-radius:12px;padding:20px;margin-top:18px;break-inside:avoid}h1{line-height:1.15}h2{margin:0 0 12px}strong{color:#006e62}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}th,td{text-align:right;border-bottom:1px solid #dfe6ec;padding:7px}th:first-child,td:first-child{text-align:left}th{background:#e5efee}p{max-width:950px}td.plus{color:#007361}td.minus{color:#a02e24}details{margin-top:16px}summary{cursor:pointer} @media print{body{background:white;font-size:12px}}</style>
<strong>H73 · DreamReasoner-8B · K4/V4</strong><h1>Можно ли обучить модель выбирать следующую позицию?</h1>
<p>26 задач · 52 генерации · 9 740 спорных шагов · 4 090 дополнительных состояний · 432 модели</p>
<p>Цель — совпадение позиции раскрытия с полным BF16 на сохранённом состоянии. Результаты не измеряют изменение точности конечных ответов. Все значения усреднены по трём seed.</p>''']
out=p.append
def table(header,rows,bal=False):
 out('<table><tr>'+''.join('<th>'+v+'</th>' for v in header)+'</tr>')
 for row in rows:
  out('<tr>')
  for i,v in enumerate(row):
   cls=''
   if bal and i>0:cls='plus' if float(v.replace(',','.'))>0 else 'minus' if float(v.replace(',','.'))<0 else ''
   out(f'<td class="{cls}">{v}</td>')
  out('</tr>')
 out('</table>')
if Path('findings.txt').exists():out('<section><h2>Выводы</h2>'+''.join('<p>'+html.escape(line)+'</p>' for line in Path('findings.txt').read_text(encoding='utf-8-sig').splitlines())+'</section>')
out('<section><h2>Варианты</h2>')
table(['Модель','Параметры'],zip(['A · Линейная разность с L2','B · Проекция разности до четырёх чисел','C · Общий энкодер и две позиции','D · Антисимметричная разность оценок','E · Проекция и признаки декодера','F · Вариант E с двойным штрафом за потерю'],[4097,16393,16397,16392,16407,16407]))
out('</section>')
for r,title in R.items():
 out('<section><h2>'+title+'</h2><p>ROC-AUC. Слева источник обучения, справа цель проверки. Для пяти групп показано среднее по группам, для остальных вариантов метрика рассчитана по объединённым шагам каждой проверки.</p>')
 table(['Направление',*C],[[q[s]+' → '+q[t],*[fmt(V[r,s,t,c]['auc']) for c in C]] for s in q for t in 'QK'])
 for t in 'QK':
  out('<h3>'+q[t]+' · обучение на том же квантователе</h3>')
  table(['Модель','Обучение','Проверка','Разрыв','Pure','Mixed','Мин – макс'],[[c,*[fmt(v[k]) for k in ['train_auc','auc','gap','pure_auc','mixed_auc']],fmt(v['auc_min'])+' – '+fmt(v['auc_max'])] for c in C for v in [V[r,t,t,c]]])
 out('<details open><summary>Баланс исправлений и потерь при разных порогах</summary><p>Зелёный цвет означает положительный баланс. Проценты — доля самых высоких оценок на обучении. Пороги 0,50 и 0,60 фиксированы. При смене домена охват может измениться.</p>')
 for s in q:
  out('<h3>Обучение · '+q[s]+'</h3>')
  table(['Тест / вариант','1%','5%','10%','20%','0,50','0,60'],[[q[t]+' / '+c,*[fmt(W[r,s,t,c,k]['net'],1) for k in ['train1','train5','train10','train20','p50','p60']]] for t in 'QK' for c in C],True)
 out('</details></section>')
out('<section><h2>Как читать результаты</h2><p>Для AUC рассматриваются шаги, где BF16 предпочитает одного из двух кандидатов. Pure и Mixed сравнивают исправимые нарушения каждого типа с исходно верным выбором. Для баланса учитываются все спорные шаги. Число исправленных Pure плюс Mixed минус испорченные Stable даёт баланс. Seed повторяют задачи, их нельзя считать независимыми тестами.</p><p>В режиме F штраф меняет масштаб выходных оценок. Сравнение при одном пороге не означает одинаковое число переключений. Подробные таблицы и методика находятся в ZIP.</p></section></html>')
Path('H73.html').write_text(''.join(p),encoding='utf8')
if 'pack' not in sys.argv:sys.exit(0)
assert len(list(Path('runs').glob('*.pt')))==24
assert 'COMPLETE' in Path('score.log').read_text()
assert Path('events.csv').read_bytes()==Path('rechecked.csv').read_bytes()
files=sorted(i for i in Path('.').rglob('*') if i.is_file() and '__pycache__' not in i.parts and i.name not in ['SHA256.txt','rechecked.csv'])
sums={i.as_posix():hashlib.sha256(i.read_bytes()).hexdigest() for i in files}
Path('SHA256.txt').write_text(''.join(f'{v}  {k}\n' for k,v in sums.items()))
out=Path.home()/'Downloads/H73_Offline_52.zip'
with zipfile.ZipFile(out,'x',zipfile.ZIP_DEFLATED,compresslevel=2) as z:
 for k in [*sums,'SHA256.txt']:z.write(k)
with zipfile.ZipFile(out) as z:
 assert z.testzip() is None and all(hashlib.sha256(z.read(k)).hexdigest()==v for k,v in sums.items())
 print(out,len(z.namelist()),out.stat().st_size,hashlib.sha256(out.read_bytes()).hexdigest())
shutil.copyfile('H73.html',out.with_suffix('.html'))
