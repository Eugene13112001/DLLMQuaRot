from common import *
import hashlib,zipfile
def table(h,rows):
 return '<table><tr>'+''.join('<th>'+v+'</th>' for v in h.split('|'))+'</tr>'+''.join('<tr>'+''.join('<td>'+str(c)+'</td>' for c in r)+'</tr>' for r in rows)+'</table>'
def fmt(v):return f'{float(v):.3f}'.replace('.',',')
def pct(v):return f'{100*float(v):.1f}%'.replace('.',',')
q={'Q':'QuMix','K':'dLLM-KVQ'}
doc="""<!doctype html><html lang="ru"><meta charset="utf-8"><title>H78 · Судьба второй позиции</title><style>body{max-width:1000px;margin:4% auto;padding:0 3%;color:#142f48;font:17px/1.53 Segoe UI,Arial}h2{color:#006963;margin-top:1.6em}table{width:100%;border-collapse:collapse;font-size:15px}th,td{text-align:right;padding:8px;border-bottom:1px solid #d5e0e5}th{background:#12304a;color:white}td:first-child,th:first-child{text-align:left}tr:nth-child(even){background:#eff7f5}section{border-left:4px solid teal;padding:10px 20px;background:#eff8f6}table{break-inside:avoid}</style>
<h1>H78 · Что происходит со второй позицией?</h1>
<section>Конкурент раскрывается быстро, но примерно в трёх случаях из десяти модель успевает изменить токен. Риск смены можно предсказать по истории K4/V4. Выбор правильной очередности по BF16 оказался существенно сложнее.</section>
<p>Основная выборка — H35 с H17 на 113 задачах AIME и Omni-MATH и H64 с обычным K4/V4 на 26 задачах математики и кода. В архиве 768 трасс и 104 069 проверок с дополнительными режимами H77. Повторные режимы одной задачи не являются независимыми задачами. Источник — локальные завершённые трассы. Нет новых генераций.</p>
<h2>A–C · Уверенность, смена токена и задержка</h2>
<p>A — исходный лидер K4/V4, B — второй кандидат, при равенстве остальных предпочтение меньшему индексу. Если выбран A, отслеживается B, если B — A. Из 40 878 основных шагов в 892 выбран третий кандидат. Для них обе позиции записаны в third.csv отдельно. Уверенность — максимум вероятности в оставшейся позиции, даже если изменился токен. Задержка измеряется в итерациях до раскрытия. Смена к раскрытию сравнивает окончательно зафиксированный токен с исходным предложением.</p>"""
ab=read('ABC')
doc+=table('Трассы|Шаги|Δ уверенности|Смена сразу|Смена к раскрытию|Следом|За ≤3 шага|Ср. шагов',[[r['kind']+' '+q[r['mode']],r['n'],fmt(r['delta']),*[pct(r[v]) for v in ['changed','final_change','next_pick','p3']],fmt(r['delay'])] for r in ab if r['kind'] in ['H35','H64'] and r['action']==r['cat']=='all'])
doc+='<h2>D · Расхождение с BF16</h2><p>Для сопоставимости ниже оставлен только фактический выбор A. Same — BF16 также выбрал A. Pure и Mixed — BF16 выбрал другую позицию. В Pure оба предложенных токена совпали у K4/V4 и BF16 на позициях их лидеров, в Mixed изменился хотя бы один. Лидер BF16 иногда находится ниже второй позиции K4/V4. Тип известен только при аудите.</p>'
doc+=table('Трассы|Тип|Шаги|Смена сразу|Смена к раскрытию|Δ уверенности|Ср. шагов',[[r['kind']+' '+q[r['mode']],r['cat'],r['n'],pct(r['changed']),pct(r['final_change']),fmt(r['delta']),fmt(r['delay'])] for r in ab if r['kind'] in ['H35','H64'] and r['action']=='A' and r['cat']!='all'])
doc+='<p>Смена сразу, Mixed минус Pure. Разности усреднены при одинаковом количестве скрытых позиций внутри одной задачи, затем по задачам. Двусторонний тест случайной смены знака по задачам, 100 000 повторов, поправка Холма на четыре сравнения. Исследовательский анализ, выбранный после просмотра данных.</p>'
doc+=table('Трассы|Задач|Разница, п.п.|p Holm',[[r['dataset']+' '+q[r['mode']],r['tasks'],fmt(100*float(r['delta'])),fmt(r['holm'])] for r in read('mixed_test')])
doc+='<h2>E–F · Прогноз до раскрытия и перенос</h2><p>ROC-AUC. changed — смена токена на следующей итерации, final — к моменту фиксации, next — раскрытие на следующей итерации, rise — рост уверенности, priority — выбор B эталоном при выборе из A/B. Первые четыре цели измеряют исход фактической политики, не обе потенциальные ветви. Логистическая регрессия с L2, одинаковый суммарный вес задач. 11 исходных признаков или 48 с динамикой за четыре шага. Ни исход операции, ни BF16 не поданы на вход. Пять разбиений H74, задача удерживается сразу для двух квантователей. Последний столбец — обучение только на другом наборе.</p>'
M=read('metrics')
def metric(r,f,s,route):
 return fmt(next(x['auc'] for x in M if x['feature']==f and x['train']==s and x['route']==route and all(x[t]==r[t] for t in ['dataset','target','goal','group'])))
doc+=table('Трассы|Цель|Текущий шаг|С историей|Другой квантователь|Другой набор',[[r['dataset']+' '+q[r['target']],r['goal'],metric(r,'current','both','cv'),fmt(r['auc']),metric(r,'history','K' if r['target']=='Q' else 'Q','cv'),metric(r,'history','both','external')] for r in M if r['feature']=='history' and r['route']=='cv' and r['train']=='both' and r['group']=='all'])
doc+='<p>Правило выбрать B при прогнозе priority выше 0,5 применено на всех проверках. Когда BF16 выбрал третью позицию, баланс равен нулю. Значения рассчитаны на записанных состояниях и не измеряют конечную точность.</p>'
doc+=table('Трассы|Замен|Исправлено|Потеряно|Баланс',[[r['kind']+' '+q[r['target']],r['swaps'],r['fixed'],r['spoiled'],int(float(r['net']))] for r in read('priority_policy') if r['train']=='both'])
doc+='<h2>Первые расхождения в парных ветвях</h2><p>Для H17 и обычного K4/V4 найдено 160 пар с одинаковыми наблюдаемыми записями вплоть до выбора A или B. Проверены скрытые позиции, предсказанные токены, уверенности и история решений. Полные внутренние состояния не проверялись. В 154 парах BF16 предпочёл A или B. Сравниваем, как часто у второго кандидата меняется токен на следующем шаге. В двух ветвях он относится к разным позициям. Для более поздних шагов возможны новые вмешательства H17.</p>'
doc+=table('Метод|Пар|Первым лидер BF16|Первым другой|p знакового теста',[[q[r['mode']],r['n'],pct(r['bf_first']),pct(r['other_first']),fmt(r['p'])] for r in read('bf_first') if r['group']=='all' and r['kind']=='H35' and r['metric']=='changed'])
doc+='<h2>Длина и финальные ответы</h2><p>Смена токена сразу после решения в первых и вторых 4 096 токенах одной генерации длиной ≥8 192. Привязка по началу блока, равные веса задач. Доверительный интервал по 2 000 бутстрэп-выборкам задач без поправки.</p>'
doc+=table('Трассы|Задач|До 4К|4–8К|95% ДИ разницы',[[r['kind']+' '+q[r['mode']],r['tasks'],pct(r['first']),pct(r['second']),pct(r['lo'])+' … '+pct(r['hi'])] for r in read('D') if r['kind'] in ['H35','H64'] and r['action']=='all' and r['test']=='depth_all' and r['metric']=='changed'])
doc+="""<p>В серии из 192 корреляций Спирмена с полной длиной после Холма сохранилась только связь с задержкой Mixed на дополнительных трассах QuMix BF-rank. В H35 и H64 ни одна не сохранилась. В H77 изучалась другая величина — частота расхождений выбора позиции с BF16.</p>
<p>G. Для H35 отдельно сравнили 15 исправлений и 8 потерь QuMix, 13 исправлений и 8 потерь dLLM-KVQ с задачами той же исходной правильности. Среди 80 тестов Манна — Уитни по признакам конкурента после Холма нет значимых. Доказательств влияния одиночной замены на правильность решения пока недостаточно.</p>
<h2>Файлы и повтор анализа</h2><p>Q — QuMix, K — dLLM-KVQ. В events.csv одна строка на проверку. Для третьей позиции поля конкурента равны −1. ABC.csv и D.csv содержат статистику, matched.csv — парные разности при одинаковой заполненности блока. G.csv, length.csv, correlations.csv — итоги по задачам и длине. pairs.csv и bf_first.csv — парные ветви. В metrics.csv для priority категории Pure и Mixed сравниваются каждая с Same. Модели для остальных целей проверены на этих подгруппах по отдельности.</p>
<p>Для повторения из таблиц запустите train.py, describe.py, testmix.py, verify.py и direction.py. Для извлечения prepare.py и branch.py нужны локальные исходники H77 и исходные трассы. Модели в models.npz содержат средние, стандартные отклонения, свободный член и коэффициенты. scores.npz и inputs.npz следуют первым 40 878 строкам events.csv. transfer_scores.npz содержит прогнозы для всех строк, применять с масками целей из verify.py. Дополнительные режимы используют разбиение H35 для общих задач. Проверено воспроизведение прогнозов всех 160 моделей.</p></html>"""
Path('H78.html').write_text(doc,encoding='utf8')
out=Path.home()/'Downloads'
(out/'H78_Offline.html').write_text(doc,encoding='utf8')
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
fs=sorted(f for f in Path('.').iterdir() if f.is_file() and f.name!='SHA256.txt')
Path('SHA256.txt').write_text(''.join(sha(f)+'  '+f.name+'\n' for f in fs))
a=out/'H78_Offline.zip'
with zipfile.ZipFile(a,'w',zipfile.ZIP_DEFLATED,compresslevel=2) as z:
 for f in fs+[Path('SHA256.txt')]:z.write(f)
with zipfile.ZipFile(a) as z:
 assert z.testzip() is None
 for f in fs:assert hashlib.sha256(z.read(f.name)).hexdigest()==sha(f)
 print(len(z.namelist()),a.stat().st_size,sha(a))
