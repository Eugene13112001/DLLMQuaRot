import csv,html
from pathlib import Path
def read(n):return list(csv.DictReader(open(n+'.csv')))
curves=read('curves');pol=read('policies')
D={(r['run'],r['source'],r['target'],r['model'],int(r['size']),r['group']):r for r in curves}
W={(r['run'],r['source'],r['target'],r['model'],int(r['size']),r['policy']):r for r in pol if r['group']=='gate'}
sizes=[4,8,12,16,20,23];qs={'Q':'QuMix','K':'dLLM-KVQ','both':'Оба'}
C='ABCDEF';colors=['#06796b','#2254b3','#ae3a2a','#9a5c08','#6434a3','#52677c']
names=['Логистическая регрессия','MLP на признаках декодера','Два вектора слоя 35','Разность на слое 35','Объединение четырёх слоёв','Две головы и признаки декодера']
def fmt(x,d=3):return f'{float(x):.{d}f}'.replace('.',',')
def get(s,t,c,n,run='main'):return D[run,s,t,c,n,'gate']
parts=['''<!doctype html><html lang="ru"><meta charset="utf-8"><title>H72 · Порядок раскрытия</title><style>
body{font:16px/1.5 Segoe UI,Arial;color:#132e47;background:#f4f6f7;margin:0}main{max-width:1080px;margin:auto;padding:32px}h1{font-size:36px;line-height:1.15}h2{margin-top:34px}strong{color:#006e62}section{background:white;padding:20px;margin:12px 0;border-radius:12px;break-inside:avoid}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}th,td{text-align:right;border-bottom:1px solid #dfe6ec;padding:7px}th:first-child,td:first-child{text-align:left}th{background:#e5efee}svg{width:100%;font-size:13px;fill:#274261}b{display:inline-block;margin-right:16px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:16px}p{max-width:920px}@media print{body{background:white;font-size:12px}main{padding:0}}</style><main>
<strong>H72 · DreamReasoner-8B · K4/V4</strong><h1>Как меняется выбор позиции с ростом обучающей выборки</h1>
<p>26 задач · 52 генерации · 3 seed · 6 архитектур · 648 обученных моделей</p>
<p>На каждом сохранённом состоянии проверяем, совпадёт ли выбор позиции с BF16. Для AUC учитываются шаги с победой одного из двух кандидатов. Для баланса переключений учитываются все спорные шаги. Это не оценка правильности конечного ответа.</p>''']
out=parts.append
def table(headers,vals):
 out('<table><tr>'+''.join('<th>'+v+'</th>' for v in headers)+'</tr>')
 for row in vals:out('<tr>'+''.join('<td>'+str(v)+'</td>' for v in row)+'</tr>')
 out('</table>')
def graph(t,which):
 lo,hi=(.40,.70) if which=='auc' else (.4,1)
 X=lambda x:42+(x-4)*408/19
 Y=lambda y:215-192*(y-lo)/(hi-lo)
 out('<div><strong>'+qs[t]+'</strong><svg viewBox="0 0 480 252">')
 for i in range(7):
  y=lo+i*(hi-lo)/6;h=Y(y);color='#71899a' if abs(y-.5)<.001 else '#e4e9ec'
  out(f'<path d="M40 {h} H462" stroke="{color}"/><text x="0" y="{h+4}">{fmt(y,2)}</text>')
 for n in sizes:out(f'<text x="{X(n)}" y="238" text-anchor="middle">{n}</text>')
 for c,col in zip(C,colors):
  dots=[(X(n),Y(float(get(t,t,c,n)[which]))) for n in sizes]
  pts=' '.join(f'{x},{y}' for x,y in dots)
  out(f'<polyline points="{pts}" stroke="{col}" stroke-width="2.2" fill="none"/>')
  for n,(x,y) in zip(sizes,dots):out(f'<circle cx="{x}" cy="{y}" r="3" fill="{col}"><title>{c} · {n} · {fmt(get(t,t,c,n)[which])}</title></circle>')
 out('</svg></div>')
out('<section>'+''.join(f'<b style="color:{color}">{c} · {title}</b>' for c,color,title in zip(C,colors,names))+'</section>')
out('<section><h2>Сколько спорных шагов дали обучающие задачи</h2><p>Суммарно по двум квантователям. На 23 задачах состав одинаков, меняются начальные веса, маски dropout и порядок мини-пакетов.</p>')
counts={(int(b['seed']),int(b['size'])):b['train_n'] for b in read('splits') if b['source']=='both' and b['run']=='main'}
table(['Seed',*map(str,sizes)],[[k,*[counts.get((k,n),'–') for n in sizes]] for k in (7201,7202,7203)])
out('</section>')
for key,title in [('auc','Проверка на трёх отложенных задачах'),('train_auc','Качество на обучающих шагах')]:
 out('<section><h2>'+title+'</h2><p>По горизонтали число назначенных задач. По вертикали средний ROC-AUC по трём seed. Обучение и проверка на одном квантователе. Шкалы графиков обучения и проверки различаются.</p><div class="grid">')
 for t in 'QK':graph(t,key)
 out('</div></section>')
for t in 'QK':
 out('<section><h2>'+qs[t]+' · 23 задачи</h2>')
 table(['Модель','Обучение','Проверка','Мин – макс','Pure','Mixed'],[[c,fmt(r['train_auc']),fmt(r['auc']),fmt(r['auc_min'])+' – '+fmt(r['auc_max']),fmt(r['pure_auc']),fmt(r['mixed_auc'])] for c in C for r in [get(t,t,c,23)]])
 out('<p>Pure и Mixed сравнивают исправимые смены каждого типа с исходно верным выбором. В проверке всего 32 случая Mixed у QuMix и 10 у dLLM-KVQ до исключения победителей за пределами пары.</p></section>')
for run,n,title in [('main',23,'Смешанная выборка → валидация'),('code',13,'Код → математика'),('math',10,'Математика → код')]:
 out('<section><h2>'+title+'</h2><p>ROC-AUC при максимальном числе обучающих задач в этом режиме. Слева источник обучения, справа цель проверки.</p>')
 table(['Направление',*C],[[qs[s]+' → '+qs[t],*[fmt(get(s,t,c,n,run)['auc']) for c in C]] for s in qs for t in 'QK'])
 out('</section>')
for s in qs:
 out('<section><h2>Селективность · обучение на '+qs[s]+'</h2><p>Баланс исправлений и потерь, в среднем по трём seed, на отложенных задачах. Проценты задают долю верхних оценок на обучении. p 0,5 и 0,6 — фиксированные пороги.</p>')
 table(['Проверка','Модель','1%','5%','10%','20%','p 0,5','p 0,6'],[[qs[t],c,*[fmt(W['main',s,t,c,23,k]['net'],1) for k in ['train1','train5','train10','train20','p50','p60']]] for t in 'QK' for c in C])
 out('</section>')
out('<h2>Границы исследования</h2><p>Основной тест — code029, omni009 и omni029 из H70. Разброс seed описывает выбор обучающих задач и инициализацию. Три seed не увеличивают число независимых тестовых задач. В math013 отсутствовали спорные шаги QuMix. Тестовые домены в дополнительных опытах включают все задачи противоположного домена. Результаты нельзя использовать для точного прогноза качества на 100 или 1000 задачах.</p></main></html>')
Path('H72.html').write_text(''.join(parts),encoding='utf8')
outcomes="""<section><h2>Что показали три повтора</h2><p>Устойчивого роста на отложенных задачах не видно. Для модели C на QuMix при переходе от 4 к 23 задачам AUC изменился с 0,514 до 0,509, на dLLM-KVQ с 0,554 до 0,535. При 23 задачах обучающий AUC равен 0,960 и 0,913. Сильное переобучение сохраняется.</p><p>Правило H71 с моделью A на QuMix и порогом верхнего 1% дало баланс −1, −1, 0 на QuMix и 0, 0, −1 на dLLM-KVQ. Новый кандидат B с обучением на QuMix и порогом 0,60 дал +3, +2, +1 и +1, +2, +1 соответственно. Это результат просмотра множества вариантов. Все исправления пришлись на три шага одной задачи QuMix и два шага одной задачи dLLM-KVQ. При обучении на коде и проверке на математике тот же вариант терял от 10 до 19 верных выборов в каждом запуске. Универсального правила пока нет.</p></section>"""
p=Path('H72.html')
p.write_text(p.read_text(encoding='utf8').replace('<section>',outcomes+'<section>',1),encoding='utf8')
