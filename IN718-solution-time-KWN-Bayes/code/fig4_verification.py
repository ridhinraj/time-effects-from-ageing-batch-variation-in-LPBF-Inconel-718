import json,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from PIL import Image
plt.rcParams.update({'font.size':10})
S=json.load(open('../runs/recovery2_summary.json'))
fits=['Mnull','M0','M1','M2']; lab={'Mnull':'null','M0':'M0','M1':'M1','M2':'M2'}
C=np.zeros((4,4),int); D=np.zeros((4,4),int)
for o in S:
    i=fits.index(o['truth']); j=fits.index(o['best']); C[i,j]+=1
    z={f:o[f] for f in fits}; s=sorted(z.values())[::-1]
    if s[0]-s[1]>=np.log(3): D[i,j]+=1
fig=plt.figure(figsize=(15,4.8))
ax=fig.add_axes([0.13,0.17,0.22,0.68])
names=['M0+M2 combined','M0 batch-B offset','M2 nucleation sites','M1 solute','M4 segregation*']
runs=[(3.48,3.02),(2.94,2.61),(2.76,2.57),(2.42,2.40),(1.30,0.67)]
y=np.arange(len(names))[::-1]
for yy,r in zip(y,runs):
    ax.barh(yy,np.mean(r),color='#2a7de1',height=0.6)
    ax.plot(r,[yy,yy],'k|',ms=14,mew=1.5)
    ax.text(max(r)+0.08,yy,'%.1f'%np.mean(r),va='center')
ax.set_yticks(y); ax.set_yticklabels(names); ax.set_xlim(0,4.2)
ax.set_xlabel('log-evidence gain over no route effect\n(bar = mean, ticks = 2 runs; *M4 exploratory, 17 HV surrogate error)')
ax.set_title('a  [ML] Real data, 800 live points',loc='left')
for s in ['top','right']: ax.spines[s].set_visible(False)
ax2=fig.add_axes([0.45,0.17,0.19,0.68])
F=C/C.sum(1,keepdims=True)
ax2.imshow(F,cmap='Blues',vmin=0,vmax=1)
for i in range(4):
    for j in range(4):
        if C[i,j]: ax2.text(j,i,'%d/%d\n%d at ≥3:1'%(C[i,j],C[i].sum(),D[i,j]),ha='center',va='center',fontsize=9,color='white' if F[i,j]>0.55 else 'black')
ax2.set_xticks(range(4)); ax2.set_xticklabels([lab[f] for f in fits]); ax2.set_xlabel("best-fitting model"); ax2.set_yticks(range(4)); ax2.set_yticklabels(['truth: '+lab[f] for f in fits])
ax2.set_title('b  [SIM] Recovery: which model wins\n(data: direct KWN + furnace ramp)',loc='left')
old=Image.open('../figures/fig4_panel_c_source.png')
w,h=old.size; c=old.crop((int(w*0.635),0,w,h))
ax3=fig.add_axes([0.655,0.0,0.345,1.0]); ax3.imshow(c); ax3.axis('off')
fig.savefig('../figures/fig4_verification_v2.png',dpi=150)
print(C,D)
