"""Independent local checks of specific statements. No generated code is run."""
from itertools import permutations, product
from math import sqrt,prod,isclose
from fractions import Fraction as F

def run(save):
    data=[]
    def record(task,step,actual,expected):
        assert actual==expected
        data.append(dict(task=task,step=step,computed=str(actual),expected=str(expected)))
    record('aime/2023','telescope',prod(F(k+1,k+2) for k in range(4,64)),F(1,13))
    record('aime/2028','nonzero interior levels',sum(0<abs(k)<7 for k in range(-7,8)),12)
    record('aime/2028','roots',150-1-5-5,139)
    record('aime/2045','black corners',sum((i+j)%2==0 for i,j in product([1,8],repeat=2)),2)
    record('aime/2054','5B-3R with n=18 and R=11',5*(18-11)-3*11,2)
    record('aime/65','r',F(80+89-41,2),64)
    def det(r):return 41*(80*89-r*r)-16*(16*89-25*r)+25*(16*r-80*25)
    record('aime/65','Gram r=34',det(34),198940)
    record('aime/65','Gram r=64',det(64),102400)
    record('aime/65','V squared by two methods',F(det(64),36),F(2*32*50*128,144))
    record('math/geometry/547','area factor',F(3*3,2)/F(1,2),9)
    record('math/intermediate_algebra/1454','dy(80/3,40)',F(40,50)-F(10,1)/F(50,3),F(1,5))
    val=lambda x,y:sqrt(x*x+400)+sqrt(y*y+900)+sqrt((x-40)**2+(y-50)**2)
    record('math/intermediate_algebra/1454','smaller feasible value',isclose(val(20,30),70*sqrt(2)) and val(20,30)<val(80/3,40),True)
    # Two distinct upward-closed sets with identical intersection with 1..7.
    U={8*x+9*y for x in range(101) for y in range(101) if 8*x+9*y<=100}
    W=U|{10+x for x in U if 10+x<=100}
    record('omni/1369','S and S union (10+S), element 10 absent/present, same 1..7',
           (10 not in U,10 in W,U.intersection(range(1,8))==W.intersection(range(1,8))),(True,True,True))
    i=[1,2,4,5,6]
    assert max(b-a for a,b in zip(i,i[1:]))<=2
    record('omni/3856','++-- at 1,2,4,5,6',sum([1,1,-1,-1][(j-1)%4] for j in i),3)
    record('omni/2234','positive tan vs negative RHS on (0,pi/2), index shift',199+1,200)
    # Exact lattice counts; independent enumeration of all corner inequalities.
    lattice=[]
    for R in range(1,21):
        for i in range(-R,R+1):
            js=range(-R,R+1)
            truth=sum(all((2*i+x)**2+(2*j+y)**2<=4*R*R for x,y in product([-1,1],repeat=2)) for j in js)
            checked=sum((2*abs(i)+1)**2+(2*abs(j)+1)**2<=4*R*R for j in js)
            assert truth==checked
            lattice.append(dict(radius=R,i=i,truth=truth,checked=checked))
    save(lattice,'lcb6.csv')
    record('lcb/6','columns -1 and 0, R=1',[r['truth'] for r in lattice[:2]],[0,1])
    seq=[x for x in permutations(range(1,5)) if all((a-b)%2 for a,b in zip(x,x[1:]))]
    save([dict(rank=i+1,perm=''.join(map(str,x)),odd_first=x[0]%2) for i,x in enumerate(seq)],'lcb104.csv')
    record('lcb/104','first digits in order',[x[0] for x in seq],[1,1,2,2,3,3,4,4])
    # H=4, W=3, rows from least significant bits. Count ones after all transformations.
    rows=['011','010','001','000']
    cols=[sum(int(x[j])<<i for i,x in enumerate(rows)) for j in range(3)]
    allowed=set(cols)|{15^x for x in cols}
    trials=[]
    for r in range(16):
        for c in range(8):
            ones=sum(int(rows[i][j])^((r>>i)&1)^((c>>j)&1) for i in range(4) for j in range(3))
            trials.append(dict(rows=r,cols=c,candidate=int(r in allowed),ones=ones))
    save(trials,'lcb85.csv')
    record('lcb/85','exhaustive vs restricted minimum',(min(x['ones'] for x in trials),min(x['ones'] for x in trials if x['candidate'])),(3,4))
    save(data,'checks.csv')
