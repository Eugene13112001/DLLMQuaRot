from stats import *
from tokenizers import Tokenizer
tk=Tokenizer.from_file(str(src(150,'tokenizer.json')))
d=get('cases.csv.gz')
v={h:(s,t) for h,s,t in lines('sequences.jsonl.gz')}
# Anchors are reviewed excerpts from the rejected branch. The anchor need not be the first logical error.
cases={
180:('limit','recompute transformation','Координаты B те же. Ветка B возвращается к замене переменной в уравнении четвёртой степени и обрывается. A вычисляет площадь 288/5.'),
185:('limit','recompute transformation','Стороны описаны как горизонтальная и вертикальная в обеих ветвях. Теперь та же незаконченная трасса из #180 играет роль A, а B получает 293.'),
487:('geometry','n = 112','Вначале меняются пробелы в AK=AL=14. A получает коэффициент площади 104 по координатам. B вычитает площади треугольников и получает 112.'),
500:('geometry','n = 112','Обе ветви ищут площадь BKLC. Здесь то же решение с 112 из #487 выступает как A, вторая ветвь находит 104.'),
526:('count','F_7=13','Определение шага хорды почти одинаково. Для цикла длины 12 ветвь A считает 13 совершенных паросочетаний. На простом чётном цикле их два, выбор первого ребра определяет остальные. B получает 113.'),
976:('loop','t x_A - 8k','Обе начинают с корня t=1. A использует делимость и суммирует четыре длины. B повторяет выражение с x_A до лимита.'),
1003:('count','16/231','Разные способы подсчёта пар с буквой G. В A вероятность 128/693, в B 16/231. Итоги 821 и 247.'),
1188:('cases','smallest positive is 134','Обе обсуждают четвёртые степени. A оставляет 134 и 155, пропуская меньший корень 110. Независимая проверка всех остатков даёт 110, 134, 155 и 179.'),
1379:('limit','exact fractions','Обе обсуждают связь OI, R и r. В B вычисление с дробями прерывается по бюджету. A доходит до суммы 175+48.'),
1433:('loop','1+1+4','Начало совпадает по смыслу, выбран один 4-цикл. B повторяет уже исключённый вариант 1+1+4. A завершает подсчёт.'),
1442:('arithmetic','+15=495','В B записано 380+15=495, затем добавлена единица. Для тех же восьми слагаемых сумма равна 396. Разница возникает в сложении.'),
1661:('guess','maybe answer is 58','Общий критерий нулевой суммы. В A проверка корней не закончена, 58 прямо названо догадкой. B сравнивает два решения и выбирает 132.'),
1740:('geometry','answer 179','Разные трактовки поворота и перпендикулярности приводят к разным площадям ещё до округления до 156 и 179.'),
2200:('count','28*90=2520','B считает один вклад 2520. A суммирует вклады размеров пересечения 0, 1, 2 и получает 2520+40320+2520=45360.'),
2208:('loop','n = 3002? zero','A повторяет 3001, 3002, 3003 с нулевым произведением. B переходит к 3004 и находит 11.'),
2225:('cases','k=199','Разная индексация положительных решений около асимптот тангенса. A считает первым интервал k=0, получает 313. В B оценка около 629,89 даёт 314.'),
2270:('limit','earlier assumption','После перебора малых примеров ветвь B обнаруживает проблему с единичным вкладом, но не заканчивает вывод. В A ответ −1.'),
2271:('cases','p ≡ 8','Обе обсуждают дискриминант. A дополнительно включает простые с остатком 8 по модулю 9. B оставляет только 3.'),
2272:('loop','then p','Рассуждение о нулевом остатке одинаково. B повторяет сравнение p ≡ 1. В A получено 3.'),
2295:('algebra','λ=4','Разные допустимые конфигурации корней дают оценки 4 и 1 для одной целевой функции. Сохранена исходная оценка проверяющей системы.'),
4476:('loop','1+1+4','Обе рассматривают транспозицию или две неподвижные точки. B повторяет разбиение 1+1+4, A завершает с 396.'),
4583:('geometry','minimum value is 100','A объявляет минимум 100 в точке (80/3,40). B находит значение 70√2 в (20,30). Оно меньше 100.'),
4590:('limit','5040000000','Обе начинают с одного равенства геометрической прогрессии. B перечисляет числа со всё большим количеством нулей. Формальный детектор короткого цикла не сработал.'),
4629:('algebra','-331/3','После общего предположения о частном решении расходятся коэффициенты. A суммирует 221 и −994/3. B складывает −663 и 994.'),
4645:('algebra','is 5','Обе используют симметрические суммы. В A расчёт через дискриминанты даёт 5, в B учёт кратности даёт −180/2.'),
4652:('loop','(1/128)','Допустимые степени совпадают. B повторяет произведение вероятностей. A доходит до числителя 1167.'),
4658:('guess','likely minimal','Обе кодируют ответ четырьмя цифрами. B предполагает минимум 9, A проверяет набор с 7 и получает 7521.'),
4665:('loop','∫_1','Обе применяют одну замену. В B повторяется одно и то же неравенство для интеграла, A завершает с пределом 1.'),
4672:('cases','largest k = 1','Условия связности цветов приводят к разным выводам о достижимости двух цветов. A допускает два цвета, B оставляет один.'),
4697:('count','1666','B считает допустимые циклы для каждого шага и получает 113. В A другой подсчёт по шагам даёт 1666.')}
assert set(cases)==set(d[d.answer_diff==1].id)
assert [i for i in range(289) if i**4%289==288]==[110,134,155,179]
assert sum([120,40,120,40,15,45,15,1])==396 and 70**2*2<100**2
def anchor(seq,text,word,start):
 idx=text.split('</think>')[0].rfind(word)
 assert idx>=0,word
 lo,hi=0,len(seq)
 while lo<hi:
  j=(lo+hi)//2
  if len(tk.decode(seq[:j],skip_special_tokens=False))<=idx:lo=j+1
  else:hi=j
 ix=lo-1
 assert ix>=start and word in tk.decode(seq[max(0,ix-8):ix+96],skip_special_tokens=False),word
 return ix,(ix-start)//32,text[max(0,idx-155):idx+len(word)+130]
details=[]
for _,r in d.iterrows():
 o=dict(id=r.id,uid=r.uid,mode=r['mode'],kind=r.kind,outcome=r.outcome,strict=r.strict,bl=r.bl)
 for side in 'AB':
  seq,text=v[r['sha'+side]]
  o[side+'start']=tk.decode(seq[r.bl:r.bl+128],skip_special_tokens=False)
  thought=text.split('</think>')[0].strip()
  o[side+'end']=thought[-390:]
  o[side+'answer']=text.split('</think>')[-1].strip()[-380:] if '</think>' in text else ''
  for col in ['box','length','period']:o[side+col]=r[side+col]
 if r.id in cases:
  typ,word,note=cases[r.id];side='A' if r.outcome=='fix' else 'B'
  ix,off,frag=anchor(*v[r['sha'+side]],word,r.bl)
  o.update(group=typ,note=note,failed=side,anchor=word,token=ix,blocks_after=off,excerpt=frag)
  assert (typ in ['limit','loop'])==(r.n_cap>0)
  assert (typ=='loop')==(r.n_period>0)
  if typ in ['loop','limit']:assert r[side+'cap'] and not r[side+'closed']
 elif r.outcome=='pass':o['group']='correct_equal_box' if r.same_box else 'correct_other'
 elif r.outcome=='fail':o['group']='failed_cap' if r.n_cap else 'failed_same_box' if r.same_box else 'failed_different_box' if r.n_hasbox==2 else 'failed_other'
 else:o['group']=r.outcome
 details.append(o)
dt=pd.DataFrame(details)
save(dt,'details.csv.gz')
save(dt[dt.id.isin(cases)],'review30.csv')
print(pd.crosstab(dt.group,[dt.kind,dt['mode']]))
print(dt.blocks_after.describe())
print(dt.loc[dt.id.isin([1442,1188,526,2200]),['id','bl','token','blocks_after']])
