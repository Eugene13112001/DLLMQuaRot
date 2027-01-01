"""Standalone Russian results, checksummed tables, code and local archive."""
from pathlib import Path
import hashlib, html, json, shutil, zipfile
import pandas as pd
from extract import OUT, EXPECTED

NAMES={'Q':'QuMix','K':'dLLM-KVQ'}
ARMS={'native':'K4/V4','K_only':'Только K','V_only':'Только V',
      'old_only':'Последние 32 из BF16','recent_only':'Старые из BF16',
      'restore_K':'Последние 32 до округления K','restore_V':'Последние 32 до округления V',
      'restore_both':'Последние 32 до округления K и V','history_only':'Старые из BF16, последние 32 до округления'}
DEPTH=['32–1 023','1 024–4 095','4 096–8 191','8 192–16 383','16 384–24 575']

def table(cols,rows):
    def tr(xs,tag):
        return '<tr>'+''.join(f'<{tag}>{html.escape(str(x))}</{tag}>' for x in xs)+'</tr>'
    return '<div class="scroll"><table><thead>'+tr(cols,'th')+'</thead><tbody>'+''.join(
        tr(r,'td') for r in rows)+'</tbody></table></div>'

def pc(v):return f'{100*v:.2f}%'
def pp(v):return f'{100*v:+.2f}'
def sig(v):return f'{v:.4g}' if v<.01 else f'{v:.3f}'
def read(n):return pd.read_csv(OUT/(n+'.csv'))

def make():
    check=json.loads((OUT/'validation.json').read_text())
    assert check['status']=='PASS' and check['sha256']==EXPECTED
    s=read('summary').set_index(['scope','mode','arm']).sort_index()
    tests=read('tests').set_index('test')
    fix=read('recovery').set_index(['scope','mode','arm','field'])
    def test(name,key):
        row=tests.loc[key]
        return [name,pp(row.estimate),f'{pp(row.lo)} … {pp(row.hi)}',sig(row.p),sig(row.holm)]
    testcols=['Разность','п.п.','95% ДИ','p','p Холма']
    parts=['''<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>H180-A/B · Изменение решений при квантизации KV-кэша</title>
<style>
*{box-sizing:border-box}body{max-width:1080px;margin:auto;padding:28px 4%;font:16px/1.53 system-ui,sans-serif;color:#142b3a}
header{border-top:5px solid #08786d;padding-top:18px;color:#08786d;font-weight:650}h1{font-size:clamp(28px,4vw,42px);line-height:1.13}
h2{font-size:23px;margin-top:36px}h3{margin:18px 0 4px}p{max-width:90ch}.scroll{overflow:auto}table{border-collapse:collapse;min-width:100%;
font-size:14px;font-variant-numeric:tabular-nums;white-space:nowrap}td,th{padding:9px 11px;text-align:right;border-bottom:1px solid #dfe7ea}
th{background:#e8f4f2;color:#144641}td:first-child,th:first-child{text-align:left}tr:hover{background:#f4f9fa}
small{display:block;color:#426070;margin:12px 0;overflow-wrap:anywhere}summary{cursor:pointer;color:#006359;font-weight:600;margin:12px 0}
@media print{body{padding:0}table{font-size:11px}tr,h2,h3{break-inside:avoid}h2,h3{break-after:avoid}.scroll{overflow:visible}}
</style>
<header>DreamReasoner &nbsp; / &nbsp; H180-A/B &nbsp; / &nbsp; 1 674 контекста · 787 задач · 31 806 оценок блока</header>
<h1>Как K и V меняют выбор позиции и токена</h1>
<p>На каждом входе обе схемы и BF16 получают одинаковый текст и маску. Событие <b>P</b> означает смену ведущей позиции, <b>T</b> — смену наиболее вероятного токена в позиции лидера BF16. При P без T значение в другой позиции тоже может отличаться. Расхождение с BF16 не обязательно означает ошибку в решении.</p>''']
    add=parts.append
    add('<p><b>Основной результат.</b> На одинаковых входах QuMix чаще расходится с BF16. При равном весе задач разность по позиции составляет 9,60 п.п., по токену 4,36 п.п. У QuMix замена последних 32 позиций на K и V до округления увеличивает долю полных совпадений на 4,85 п.п. Различие этого эффекта между схемами статистически не подтверждено.</p>')
    add('<h2>1. Решение в штатной точности</h2>')
    a=[]
    for m,label in NAMES.items():
        r=s.loc['all',m,'native']
        a.append([label,*[int(r[k]) for k in ['tp00','tp01','tp10','tp11']],pc(r.P),pc(r['T']),pc(r['any'])])
    add(table(['Схема','Совпали','Только P','Только T','Оба','Все P','Все T','P или T'],a))
    add('<p>В первой таблице каждый вход имеет одинаковый вес. В статистических сравнениях сначала усредняем разности внутри задачи, затем даём каждой задаче одинаковый вес. Положительная разность означает больше расхождений у первой схемы.</p>')
    add(table(testcols,[test('QuMix − dLLM-KVQ, '+k,'A/Q_minus_K/'+e)
        for k,e in [('позиция','P'),('токен','T'),('хотя бы одно','any')]]))
    add('<h2>2. Вклад ключей и значений</h2><p>Чтобы проверить K отдельно, оставляем рабочие ключи на всей длине, а V берём из независимого прогона BF16. Для проверки V делаем обратное. Замена происходит при чтении кэша. История его построения остаётся прежней.</p>')
    a=[]
    for m,label in NAMES.items():
        for arm in ['K_only','V_only','native']:
            r=s.loc['all',m,arm]
            a.append([label+' · '+ARMS[arm],pc(r.P),pc(r['T']),pc(r['any']),f'{r.pos_margin:.4f}',f'{r.token_margin:.4f}'])
    add(table(['Схема','P','T','P или T','Запас позиции','Запас токена'],a))
    add('<small>Средние запасы в логарифмах вероятностей после softmax FP32. Для позиции сравниваем лучшего кандидата в позиции BF16 с лучшим в остальных. Для токена сравниваем токен BF16 с лучшим другим в этой же позиции.</small>')
    add(table(testcols,[test(label+' · K − V, '+e,f'A/{m}/K_only_minus_V_only/{e}') for m,label in NAMES.items() for e in ['P','T']]))
    post=read('posthoc').set_index('test').loc['A/difference_KV/P']
    add(f'<small>Дополнительная проверка после просмотра основных результатов. Разность эффектов K − V для позиции между схемами {pp(post.estimate)} п.п., p без поправки {sig(post.p)}, p Холма в расширенном семействе A из 45 проверок {sig(post.holm_expanded_A)}. См. posthoc.csv.</small>')
    add('<h2>3. Что возвращают последние 32 позиции</h2><p>Сравниваем с K4/V4. «Вернули» означает совпадение с BF16 вместо расхождения, «потеряли» — обратный переход. При локальной замене берём K и V до округления при прежней квантованной истории. Независимая пересборка из BF16 дана отдельно. Во всех вариантах меняем кэш без селектора H17.</p>')
    for m,label in NAMES.items():
        add('<h3>'+label+'</h3>')
        a=[]
        for arm in ['restore_K','restore_V','restore_both','old_only','recent_only','history_only']:
            p=fix.loc['all',m,arm,'P']
            t=fix.loc['all',m,arm,'T']
            u=fix.loc['all',m,arm,'any']
            a.append([ARMS[arm],int(p.fixed),int(p.spoiled),int(p.net),int(t.net),int(u.net)])
        add(table(['Замена','P вернули','P потеряли','Итог P','Итог T','Итог совпадений обоих'],a))
    add('<p>Ниже положительный результат означает сокращение расхождений при локальной замене K и V до округления. Последние три строки проверяют разницу эффектов напрямую. Строки any учитывают расхождение хотя бы по одному из двух признаков.</p>')
    add(table(testcols,[test(label+' · '+e,f'B/{m}/native_minus_restore_both/{e}') for m,label in NAMES.items() for e in ['P','T','any']]+
        [test('Эффект QuMix − эффект dLLM-KVQ, '+e,'B/Q_minus_K_gain/restore_both/'+e) for e in ['P','T','any']]))
    add('<p>Из 263 возвратов позиции у QuMix в 251 случае совпал и токен. У dLLM-KVQ таких случаев 240 из 243. Одновременно появились 184 и 207 новых расхождений позиции соответственно.</p>')
    add('<h2>4. Зависимость от выборки</h2><p>В исходных данных H115 по одной записи на задачу и диапазон глубины. При отборе у BF16 и квантователя, давшего контекст, требовался уникальный лидер и максимум не выше 0,90. Строгий срез требует этого сразу у всех трёх схем. В длинные диапазоны попадает меньше задач.</p>')
    a=[]
    scopes=[('all','Все состояния'),('origin_Q','Контекст от QuMix'),('origin_K','Контекст от dLLM-KVQ'),
        ('strict_native','Строгий срез'),('exclude_pilot','Без пилота')]+[
        (f'depth_{i}',x+' токенов') for i,x in enumerate(DEPTH)]
    scopes.extend((x,x[7:]) for x in s.index.levels[0] if x.startswith('domain_'))
    for cut,label in scopes:
        if (cut,'Q','native') not in s.index:continue
        q,k=[s.loc[cut,m,'native'] for m in 'QK']
        a.append([label,int(q.n),int(q.tasks),pc(q.P),pc(k.P),pc(q['T']),pc(k['T'])])
    add(table(['Срез','Входы','Задачи','P QuMix','P dLLM-KVQ','T QuMix','T dLLM-KVQ'],a))
    add('<small>На всех пяти глубинах есть 42 задачи. Сравнения соседних диапазонов внутри одной задачи приведены в matched_depth.csv.</small>')
    add('<details><summary>Одинаковые 42 задачи на всех глубинах</summary>')
    a=[]
    for i,depth in enumerate(DEPTH):
        q,k=[s.loc[f'common5_depth_{i}',m,'native'] for m in 'QK']
        a.append([depth,pc(q.P),pc(k.P),pc(q['T']),pc(k['T'])])
    add(table(['Токены','P QuMix','P dLLM-KVQ','T QuMix','T dLLM-KVQ'],a))
    add('<p>У QuMix доля расхождений позиции растёт от 20/42 до 24/42. У dLLM-KVQ изменение немонотонно. Общей для обеих схем монотонной динамики по токену не видно.</p></details>')
    add('<h2>5. Границы и прогноз четырёх исходов</h2>')
    a=[]
    b=read('bounds')
    for m,label in NAMES.items():
        r=s.loc['all',m,'native']
        z=b[(b['mode']==m)&(b.arm=='native')&(b.epsilon=='actual')].iloc[0]
        a.append([label,pc(r.tie),pc(r.native_fp_diff),int(z.observed_outside),int(z.all4),int(z.only00)])
    add(table(['K4/V4','Ничьи позиций','TP изменился в FP32','Вне границ','Возможны все 4','Только совпадение'],a))
    add('<p>Радиусы измерены по фактическим возмущениям логитов. Если допустимы все четыре исхода, граница не помогает выбрать между ними. Для прогноза используем отдельные модели.</p>')
    tr=read('transfer').set_index(['source','target','model'])
    for src,dst in [('Q','K'),('K','Q')]:
        add('<h3>'+NAMES[src]+' → '+NAMES[dst]+'</h3>')
        a=[]
        for model,label in [('prior','Частоты обучения'),('H179','Таблица уверенности H179'),
                            ('KV','Ошибки K/V'),('KV_age','K/V с разделением по возрасту'),
                            ('KV_age_indep','Произведение маргинальных K/V с возрастом'),
                            ('confidence','Регрессия по уверенности'),('combined','Уверенность и ошибки K/V')]:
            r=tr.loc[src,dst,model]
            a.append([label,*[f'{r[x]:.4f}' for x in ('task_logloss','auc_P','auc_T','auc_both')]])
        add(table(['Модель','Log loss ↓','AUC P','AUC T','AUC обоих'],a))
        t=tests.loc[f'A/transfer_{src}_{dst}/H179_minus_KV_age']
        add(f'<small>H179 минус K/V с возрастом по log loss {t.estimate:+.4f}, 95% ДИ [{t.lo:+.4f}, {t.hi:+.4f}], p Холма {sig(t.holm)}. Положительное значение в пользу K/V.</small>')
    add('<p>Разбиение на пять частей по задачам. В обучении нет целевого квантователя и тестовых задач. Log loss усреднён по задачам, AUC рассчитан по состояниям. Диагностические признаки ошибок K/V требуют эталонного кэша. Модель уверенности использует штатный прогноз K4/V4. Тесты прогноза условны на полученных прогнозах, без повторного обучения внутри бутстрэпа.</p>')
    add('<h2>Границы вывода</h2><p>Проверено одно решение на фиксированном входе. В архиве нет свободного продолжения этих вмешательств до ответа. Для вывода о правильности решения нужны парные продолжения H180-C и независимая оценка ответов.</p>')
    add('<small>Разведочный анализ. 10 000 бутстрэп-выборок задач, двусторонняя смена знака разности по задаче при допущении симметрии, 50 000 повторов или полный перебор при ≤16 ненулевых разностях. Интервалы без поправки. Поправка Холма отдельно для 43 сравнений A и 90 сравнений B.</small>')
    add('<small>Исходный h180_ab.zip · SHA-256 '+EXPECTED+'</small></html>')
    (OUT/'H180_AB_analysis.html').write_text('\n'.join(parts),encoding='utf-8')

def pack():
    files=[f for f in OUT.iterdir() if f.is_file() and f.name!='SHA256.txt']
    assert all(f.suffix in ('.csv','.gz','.npz','.html','.json','.md') for f in files)
    here=Path(__file__).resolve().parent
    code=sorted([*here.glob('*.py'),*here.glob('*.md')])
    manifest={f.name:f for f in sorted(files)}
    manifest.update({'code/'+f.name:f for f in code})
    text=''.join(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+k+'\n' for k,f in manifest.items())
    target=Path.home()/'Downloads'
    archive=target/'H180_AB_analysis.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for k,f in manifest.items():z.write(f,k)
        z.writestr('SHA256.txt',text)
    with zipfile.ZipFile(archive) as z:
        assert len(z.namelist())==len(manifest)+1
        for line in z.read('SHA256.txt').decode().splitlines():
            sha,name=line.split('  ',1)
            assert sha==hashlib.sha256(z.read(name)).hexdigest()
    shutil.copyfile(OUT/'H180_AB_analysis.html',target/'H180_AB_analysis.html')
    print(archive,len(manifest),'files',archive.stat().st_size,hashlib.sha256(archive.read_bytes()).hexdigest())

if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Run without -O')
    make()
    pack()
