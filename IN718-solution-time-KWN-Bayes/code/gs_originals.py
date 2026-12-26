import numpy as np, glob, os, json, sys, re
from PIL import Image
from skimage import measure, filters
from concurrent.futures import ProcessPoolExecutor
ROOT='../micrographs'
def barlen(a):
    h,w=a.shape; c=a[int(h*0.85):,int(w*0.6):]; best=0
    for r in range(c.shape[0]):
        idx=np.where(c[r]<80)[0]
        if len(idx)<20: continue
        runs=np.split(idx,np.where(np.diff(idx)>1)[0]+1); best=max(best,max(len(x) for x in runs))
    return best
def analyse(f,thr=0.12):
    a8=np.asarray(Image.open(f).convert('L')); L=barlen(a8)
    exp={'10X':266,'20X':495,'50X':1031}; mag=next((m for m in exp if m in os.path.basename(f).upper()),None)
    src='bar'
    if mag and abs(L-exp[mag])>0.03*exp[mag]: L=exp[mag]; src='filename'
    if not mag and L<100: return dict(file=os.path.relpath(f,ROOT),bar_px=int(L),ppu=None,L_um=None,bfrac=None,src='none')
    ppu=L/100.0
    a=a8.astype(np.float32)/255; h,w=a.shape
    bg=filters.gaussian(a,sigma=max(5,40*ppu/2.66)); rel=(bg-a)/bg; dark=rel>thr
    mask=np.ones_like(dark,bool); mask[int(h*0.85):,int(w*0.6):]=False; dark&=mask
    lab=measure.label(dark,connectivity=2); keep=np.zeros(lab.max()+1,bool); minlen=9.0*ppu
    for p in measure.regionprops(lab):
        r0,c0,r1,c1=p.bbox; ext=max(r1-r0,c1-c0)
        if ext>=minlen and (p.area/(ext*ext)<0.35 or ext>3*minlen): keep[p.label]=True
    bnd=keep[lab]; sp=int(15*ppu); mg=3.0*ppu; rows=[]
    def cnt(line,valid):
        idx=np.where(line&valid)[0]
        return 0 if len(idx)==0 else 1+np.sum(np.diff(idx)>mg)
    for y in range(sp,h-sp,sp): rows.append((mask[y].sum(),cnt(bnd[y],mask[y])))
    for x in range(sp,w-sp,sp): rows.append((mask[:,x].sum(),cnt(bnd[:,x],mask[:,x])))
    rows=np.array(rows,float); Lm=(rows[:,0].sum()/ppu)/max(rows[:,1].sum(),1)
    return dict(file=os.path.relpath(f,ROOT),bar_px=int(L),ppu=ppu,L_um=round(float(Lm),2),bfrac=round(float(bnd.mean()),4),src=src,mag=mag)
if __name__=='__main__':
    fs=[f for f in sorted(glob.glob(ROOT+'/**/*.jpg',recursive=True)) if not re.search('edit|edied',f,re.I)]
    with ProcessPoolExecutor() as ex: res=list(ex.map(analyse,fs))
    json.dump(res,open('../results/grain_size_all_fields.json','w'),indent=0); print(len(res))
