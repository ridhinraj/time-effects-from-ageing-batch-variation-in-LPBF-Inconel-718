import glob,re,collections,json,numpy as np
R=collections.defaultdict(dict); eff={}
for f in glob.glob('../runs/rv_*.out'):
    for l in open(f):
        m=re.match(r'truth (\S+) (\S+) rep (\d+) effect (\S+) fit (\S+) logZ (\S+)',l)
        if m:
            t,k,r,e,fit,z=m.groups(); R[(t,k,int(r))][fit]=float(z); eff[(t,k,int(r))]=float(e)
out=[]
def wilson(k,n,z=1.96):
    if n==0: return (0,0)
    p=k/n; d=1+z*z/n; c=(p+z*z/(2*n))/d; h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/d; return (max(0,c-h),min(1,c+h))
summ={}
for key in sorted(R):
    z=R[key]
    if len(z)<4: continue
    t=key[0]; s=sorted(z.items(),key=lambda x:-x[1]); best,zb=s[0]; second=s[1][1]
    gap_true=z[t]-max(v for f,v in z.items() if f!=t)
    gnull=max(v for f,v in z.items() if f!='Mnull')-z['Mnull']
    cls='correct10' if gap_true>=np.log(10) else 'correct3' if gap_true>=np.log(3) else 'wrong3' if best!=t and zb-z[t]>=np.log(3) else 'inconclusive'
    out.append(dict(truth=t,kind=key[1],rep=key[2],effect=eff[key],best=best,gap_true=round(gap_true,2),best_effect_vs_null=round(gnull,2),cls=cls,**{f:z[f] for f in z}))
    print(key, 'eff %.0f'%eff[key], 'best',best,'gap_true %.2f'%gap_true,'effect-vs-null %.2f'%gnull, cls)
groups=collections.defaultdict(list)
for o in out: groups[(o['truth'],o['kind'])].append(o)
print()
for g,L in sorted(groups.items()):
    n=len(L); top=sum(o['best']==o['truth'] for o in L); c3=sum(o['cls'] in('correct3','correct10') for o in L); w3=sum(o['cls']=='wrong3' for o in L)
    print(g,'n',n,'true ranks first',top,'correct>=ln3',c3,wilson(c3,n),'wrong>=ln3',w3, 'median gap_true %.2f'%np.median([o['gap_true'] for o in L]),'effect-vs-null median %.2f max %.2f'%(np.median([o['best_effect_vs_null'] for o in L]),max(o['best_effect_vs_null'] for o in L)))
json.dump(out,open('../runs/recovery2_summary.json','w'),indent=1)
