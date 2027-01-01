"""Generate a standalone report and a verified local release."""
from prepare import O,D,sha
from pathlib import Path
import pandas as pd
import zipfile,json,hashlib,html,shutil
if not __debug__:raise RuntimeError('Assertions required')
here=Path(__file__).resolve().parent
assert json.loads((O/'verification.json').read_text())['status']=='PASS'
def read(n):return pd.read_csv(O/(n+'.csv'),dtype={'case':str})
t=read('sensitivity/expanded')
j=read('joint')
g=read('geometry')
m=read('metrics')
names={'K':'dLLM-KVQ','Q':'QuMix'}
title={'A':'Весь префикс','B':'Последние 32','age':'Старая и недавняя части'}
def arrow(x):return names[x.source]+' → '+names[x.target]
def pc(v):return f'{100*v:.2f}%'
def gap(x):return f'{100*x:+.2f}'
def table(header,rows):
    def tr(cells,tag):
        return '<tr>'+''.join(f'<{tag}>'+html.escape(str(c))+f'</{tag}>' for c in cells)+'</tr>'
    return '<div><table><thead>'+tr(header,'th')+'</thead><tbody>'+''.join(tr(row,'td') for row in rows)+'</tbody></table></div>'
def take(d,x):
    return d[(d.source==x.source)&(d.target==x.target)&(d['case']==x.case)]
def accuracy(contrast):
    res=[]
    for x in t[(t.source!=t.target)&(t.metric=='TP')&(t.contrast==contrast)].sort_values(['case','target']).itertuples():
        if contrast=='H174_geometry':data=take(g,x)
        else:data=take(j[j.precision==('native' if contrast=='native' else 'fp32')],x)
        v=data.set_index('model').task_acc
        assert abs(v.signed-v.absolute-x.gain)<1e-8
        res.append([title[x.case],arrow(x),pc(v.absolute),pc(v.signed),gap(x.gain),f'{gap(x.lo)} … {gap(x.hi)}',f'{x.holm_expanded:.4g}'])
    return table(['Сценарий','Обучение → тест','Без знака','Со знаком','Δ п.п.','95% ДИ','p Холма'],res)
s=['''<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>H181 · Направленная чувствительность к ошибкам K и V</title>
<style>body{max-width:1090px;margin:auto;padding:34px 4%;font:16px/1.53 system-ui,sans-serif;color:#142e40}header{font-weight:700;color:#09675d;border-top:5px solid #09675d;padding-top:13px}h1{font-size:clamp(28px,4vw,40px);line-height:1.13}h2{font-size:23px;margin-top:32px}p{max-width:96ch}div{overflow:auto}table{border-collapse:collapse;min-width:100%;font-size:14px;font-variant-numeric:tabular-nums;white-space:nowrap}td,th{padding:9px;text-align:right;border-bottom:1px solid #d5e0e4}tr:hover{background:#f0f8f6}th{background:#e8f4f2;color:#144641}td:first-child,th:first-child{text-align:left}summary{cursor:pointer;color:#08645b;font-weight:650;margin:14px 0}article{padding:14px 20px;background:#eff6fc;border-left:4px solid #2e6889}small{display:block;color:#496175;margin:12px 0}pre{white-space:pre-wrap;font:15px/1.55 system-ui} @media print{body{padding:0}table{font-size:10px}h2{break-after:avoid}tr{break-inside:avoid}}</style>
<header>DreamReasoner &nbsp; / &nbsp; H181-Offline &nbsp; / &nbsp; QuMix и dLLM-KVQ</header>
<h1>Что даёт направление ошибки K и V</h1>
<article><b>Для последних 32 позиций знак отклика на отдельные подстановки повышает точность прогноза совместного решения на 4,27–6,10 п.п.</b> Для прогноза по одним векторам ошибок кэша двустороннего подтверждения нет. Исследование касается одного шага. Правильность финального ответа здесь не измерялась.</article>
<h2>1. Совместное решение на 1 674 контекстах</h2>
<p>Измеряем, изменилась ли относительно BF16 ведущая позиция и изменился ли токен именно в позиции лидера BF16. Это четыре возможные комбинации. У обеих регрессий есть исходный запас и модули его изменений в двух отдельных проходах. Второй дополнительно известны знаки этих изменений. Цель — решение при совместной подстановке. Каждая из 787 задач имеет одинаковый вес.</p>''',accuracy('absolute_minus_signed'),
'''<small>Выбор по вероятностям FP32. Разность вычисляется до округления. Для всего префикса сравниваем отдельную квантизацию K и V, для последних 32 позиций — возврат K и V до округления. В третьем сценарии раздельно меняем старую и недавнюю части кэша. Это три сравнения на одних входах.</small>
<details open><summary>Проверка на фактических решениях декодера</summary>''',accuracy('native'),
'''<p>Исключение ничьих в FP32 также сохраняет выигрыш последнего блока в обе стороны. Полные разбиения по домену, источнику и глубине приведены в subsets.csv.</p></details>
<h2>2. Проверка формулы H174</h2>
<p>Если T — запас исходного токена относительно другого токена в той же позиции, а Y — его преимущество над сильнейшим кандидатом других позиций, то запас позиции P = Y + max(−T, 0). Эта связь выполнена на измеренных данных. Ниже прогнозируем Y и T раздельно и восстанавливаем из них P.</p>''',accuracy('H174_geometry'),
'''<p>Для локального восстановления при переносе из QuMix в dLLM-KVQ оценка положительна, но не проходит поправку Холма. Прямой прогноз двух запасов и применение формулы к двум оценкам дают разные результаты. Это проверка конечных изменений. Точные производные по кэшу не сохранялись.</p>
<h2>3. Возврат к BF16 и потеря совпадения</h2>
<p>Как часто модель со знаком обнаруживает переход к полному совпадению или от него при замене последних 32 позиций. Использованы штатные решения, подсчёт по состояниям.</p>''']
rec=read('recover')
s.append(table(['Тест','Событие','В группе','Произошло','Предсказано','Верно','Точность отбора','Полнота'],
    [[names[a.target],{'recover':'Возврат','lose':'Потеря'}[a.event],a.eligible,a.actual,a.predicted,a.correct,pc(a.precision_positive),pc(a.recall)] for a in rec[(rec.precision=='native')&(rec.model=='signed')].itertuples()]))
s.append('''<p>Пропущено больше половины потерь совпадения в обеих схемах. Автоматически считать такую модель правилом безопасного вмешательства пока нельзя.</p>
<h2>4. Проверки на других типах измерений</h2>
<p>В H144 проверяем векторы реальных ошибок последних 32 позиций через ядра косинусного сходства на 59 контекстах, 32 задачах. В H168 проверяем логику сложения 72 сдвигов при восстановлении K или V по одному слою на 78 уникальных состояниях из 88 записей, 19 задачах.</p>''')
u=t[(t.source!=t.target)&(t.contrast=='absolute_minus_signed')&t['case'].isin(['144','168'])&t.metric.isin(['P','T','M'])]
rows=[]
for x in u.itertuples():
    a=take(m,x)
    v=a[a.metric==x.metric].set_index('model').task_loss
    rows.append(['H'+x.case,arrow(x),{'P':'Позиция · MAE','T':'Токен · Brier','M':'Пара цифр · MAE'}[x.metric],x.tasks,f'{v.absolute:.4f}',f'{v.signed:.4f}',f'{x.holm_expanded:.4g}'])
s.append(table(['Данные','Перенос','Потери ↓','Задачи','Без знака','Со знаком','p Холма'],rows))
s.append('''<p>Ни в одном из этих сравнений преимущество знака не прошло общую поправку. H168 проверяет разрыв логитов двух заранее заданных цифр. Выбор других позиций после подстановок неизвестен.</p>
<small>Разведочный анализ. Группы по UID, обучение без тестовой задачи. Условные интервалы по 10 000 бутстрэп-выборкам задач. Двусторонняя смена знака при симметрии разностей. Поправка Холма по 164 проверкам, включая 18 дополнительных. Регрессии в бутстрэпе не переобучались.</small>''')
s.append('<details><summary>Формулы, источники и порядок воспроизведения</summary><pre>'+html.escape((here/'README.md').read_text(encoding='utf8'))+'</pre></details></html>')
f=O/'H181.html'
f.write_text('\n'.join(s),encoding='utf8')
shutil.copyfile(f,D/'H181.html')
files={p.relative_to(O).as_posix():p for p in O.rglob('*') if p.is_file() and p.name!='SHA256.txt'}
files.update({'code/'+p.name:p for p in here.iterdir() if p.suffix in ('.md','.py')})
dest=D/'H181_Offline.zip'
with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
    for name,p in sorted(files.items()):z.write(p,name)
    z.writestr('SHA256.txt',''.join(sha(p)+'  '+name+'\n' for name,p in sorted(files.items())))
with zipfile.ZipFile(dest) as z:
    assert len(z.namelist())==len(files)+1
    for line in z.read('SHA256.txt').decode().splitlines():
        h,k=line.split('  ',1)
        assert hashlib.sha256(z.read(k)).hexdigest()==h
print(dest,dest.stat().st_size,len(files),sha(dest))
