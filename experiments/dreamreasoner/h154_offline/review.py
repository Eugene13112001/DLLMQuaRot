from analysis import *
# Qualitative inspection only, including realized context. Never used to fit the probes.
notes={
76:'Аргумент биномиального коэффициента',
78:'Единицы суммы 116, оба порядка дают 116',
155:'Координата точки',
289:'Начало следующего уравнения на новой строке',
350:'Часть записи числа во фразе о вариантах',
431:'Ветка с L переходит к символической формуле результанта',
516:'Повторяющиеся слагаемые',
537:'Соответствие в перечислении остатков',
711:'Номер позиции',
779:'Формула со скалярным произведением и индексами',
1315:'Порог в неравенстве',
1352:'Порог или показатель степени',
1399:'Число 32 в произведении',
1859:'Часть преобразования дроби, меняется выравнивание',
2271:'Условие ненулевого дискриминанта или его вычисление',
4592:'Запись нулевого слагаемого или произведения',
4608:'Начало повторного десятичного вычисления',
4617:'Корень многочлена в записи множителя',
4628:'Коэффициент в записи функции',
4689:'Начало новой строки с факториалом'}
p=get('paired_scored.csv.gz')
z=p[p.conflict&(p.R>=24)&(p.Rdigit==1)].copy()
assert set(z.id)==set(notes)
z['interpretation']=z.id.map(notes)
save(z[['id','interpretation','uid','mode','kind','L','R','visible','left','right','Ltext','Rtext','left_gain','strict']],'digit_review.csv')
# Keep small-stratum AUC as descriptive only and conservatively count missing tests in Holm.
for file,by in [('direction',['target']),('risk',['target','sample'])]:
 f=get(file+'.csv')
 k=f.left if file=='direction' else f.events
 small=np.minimum(k,f.n-k)<10
 f.loc[small,['lo','hi','p']]=np.nan
 f['holm']=f.groupby(by).p.transform(holm)
 save(f,file+'.csv')
Path('controls_source.json').write_text(json.dumps({'153/controls.csv':sha(src(153,'controls.csv').read_bytes())}))
