import pandas as pd
a=pd.read_csv('audit.csv')
s=a.query('same==1 and retained==1 and anypersist==1').copy()
s['review']=s.id.map({2012:'need / have. Одинаковые центр (25,20) и радиус 5',2014:'Добавление is перед a permutation. Те же числа 1…9',2025:'B = / B is at. Те же координаты (15,0)',2026:'Та же цель подсчёта подмножеств с НОК 2025',2035:'Дополнительный шаг умножения. Обе ветки дают 1260/1575 = 0,8',2051:'Добавлена запятая перед and never moving',87:'Добавлено Write перед той же формулой N'})
assert len(s)==7 and s.review.notna().all() and s.effect.eq(0).all()
s.to_csv('review.csv',index=False)
assert len(pd.read_csv('direct.csv'))==62
print(s.id.tolist())
