from analysis import *
s=get('paired_scored.csv.gz')
s=s[s.conflict].copy()
d=[]
for name,g in slices(get('paired_scored.csv.gz'),True):
 for metric,y in [('save_L_vs_R',g.signed),('save_L_vs_R_next',g.signed1),('grade_L_vs_R',g.left_gain),('grade_protect_vs_delay',g.left_gain*g.signed.where(g.signed!=0))]:
  d.append(dict(group=name,metric=metric,plus=sum(y>0),minus=sum(y<0),**test(g,y)))
a=pd.DataFrame(d);a['holm']=a.groupby('metric').p.transform(holm)
save(a,'safety.csv')
out=[]
for k,g in [('pooled',s),*s.groupby('kind'),*s.groupby('mode'),('end',s[s.R>=24]),('strict',s[s.strict])]:
 for n,w in [('one',g[g.signed!=0]),('both',g[(g.Lflip+g.Rflip)==2]),('neither',g[(g.Lflip+g.Rflip)==0])]:
  y=w.left_gain
  out.append(dict(group=k,event=n,n=len(w),graded=y.count(),different=sum(y.abs()==1),lwin=sum(y==1),rwin=sum(y==-1),text_changes=sum(w.Ltext!=w.Rtext)))
save(out,'paths.csv')
print(a[a.group.isin(['pooled_end','conflict','strict'])][['group','metric','n','plus','minus','lo','hi','p','holm']].round(4).to_string(index=False))
print(out[:3])
print(s[s.id.isin([2208,2271,4583])][['id','uid','transfer_combined_changed_L','transfer_combined_changed_R','mode','kind']])
