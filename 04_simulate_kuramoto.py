"""Fixed-fraction slowing sensitivity analysis for paired delayed Kuramoto runs."""
import os
for var in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[var]='1'
from pathlib import Path
import time, argparse, concurrent.futures as cf
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist,squareform
from mesh_utils import vertices

HERE=Path(__file__).resolve().parent
OUT=HERE/'results'
HUMAN='Human (HCP-200)'
CONDS=['intact','gain75','edge5','slow25','slow50','slow75']
FIXED_CONDS=['fixed_intact','fixed_slow25','fixed_slow50','fixed_slow75']
def matrices(root):
    md=root/'mami/data'
    hd=root/'human_enigma'
    meta=pd.read_csv(md/'info/info.csv').merge(pd.read_csv(md/'info/extra_info.csv'),on=['Order','Filename'])
    one=meta.sort_values('SNR',ascending=False).drop_duplicates('Name').set_index('Name')
    cohort_path=HERE/'kuramoto_cohort.csv'
    if not cohort_path.exists():
        cohort_path=OUT/'cohort.csv'
    sample=pd.read_csv(cohort_path)
    assert len(sample)==sample.Name.nunique()==34
    for row in sample.itertuples():
        if row.Name==HUMAN:
            verts=np.vstack([vertices(hd/('conte69_32k_'+s+'.gii')) for s in ['lh','rh']])
            labels=pd.read_csv(hd/'schaefer_200_conte69.csv',header=None)[0].values
            C=np.array([verts[labels==k].mean(0) for k in range(1,201)])
            W=np.maximum(np.nan_to_num(pd.read_csv(hd/'strucMatrix_ctx_schaefer_200.csv',header=None).values,nan=0.0),0.)
            fn='HCP-200'
        else:
            sel=one.loc[row.Name]
            assert np.isclose(sel.BR,row.BR),(row.Name,sel.BR,row.BR)
            fn=str(sel.Filename)
            files=md/'connectivity/mami'
            W=np.load(files/'conn_100'/(fn+'.npy')).astype(float)
            C=np.load(files/'coords'/(fn+'.npy')).astype(float)*sel['DTI resolution']
        W=.5*(W+W.T)
        np.fill_diagonal(W,0)
        if row.Name!=HUMAN: W=np.log1p(W)
        D=squareform(pdist(C))
        assert W.shape==D.shape==(200,200) and np.isfinite(D+W).all() and W.min()>=0
        yield row.Name,fn,row.Order,row.BR,W,D
def setup(W,D,V,condition):
    if condition.startswith('fixed_'):
        V=1.0  # fixed upper speed of 3.2 m/s independent of volume
        condition=condition[6:]
    gain=(3.2*V**0.18-1.5)*(W/(W.max()+1e-12))
    v=1.5+gain
    if condition=='gain75': v=1.5+.25*gain
    if condition=='edge5':
        score=W*D
        W=W.copy()
        W[score>=np.percentile(score[W>0],95)]=0
    if condition.startswith('slow'):
        # Scale TOTAL edge speed, without a lower bound that would break the fixed fraction.
        v=v*(1-int(condition[4:])/100.)
    delay=D/v
    step=np.rint(delay).astype(int)
    i,j=np.where(W>0)
    w=(W/np.maximum(W.sum(1,keepdims=True),1e-12))[i,j]
    return (i,j,w,step[i,j],int(step.max())+3),[float(np.mean(x[i,j])) for x in [v,delay,step]]
def sim(par,seed,n=200):
    i,j,w,lag,b=par
    rng=np.random.default_rng(seed)
    omega=2*np.pi*(20.+rng.normal(0,1.5,n))/1000.
    phase=rng.uniform(0,2*np.pi,n)
    hist=phase-(np.arange(b-1,-1,-1)[:,None]*omega)
    noise=rng.normal(0,.45*np.sqrt(.001),(800,n))
    R=np.empty(500)
    # NumPy's negative indexing wraps once in the ring buffer.
    p=b-1
    for t in range(800):
        c=np.bincount(i,weights=w*np.sin(hist[p-lag,j]-phase[i]),minlength=n)
        phase=phase+omega+.025*c+noise[t]
        p=(p+1)%b
        hist[p]=phase
        if t>=300:R[t-300]=np.abs(np.mean(np.exp(1j*phase)))
    return R.mean()
def run(task):
    item,cond,seeds=task
    name,fn,order,V,W,D=item
    par,details=setup(W,D,V,cond)
    return [[name,fn,order,V,cond,s,sim(par,s)]+details for s in seeds]
def run_batch(items,conds,out_csv,workers):
    OUT.mkdir(parents=True,exist_ok=True)
    tasks=[(m,c,list(range(20))) for m in items for c in conds]
    t=time.monotonic()
    import csv
    with open(out_csv,'w',newline='') as f, cf.ProcessPoolExecutor(workers) as pool:
        wr=csv.writer(f)
        wr.writerow('Name Filename Order BR condition seed R mean_v_m_s mean_delay_ms mean_rounded_ms'.split())
        for k,r in enumerate(pool.map(run,tasks),1):
            wr.writerows(r)
            f.flush()
            if k%6==0 or k==len(tasks): print(out_csv.name,k,len(tasks),r[0][0],round(time.monotonic()-t,1),flush=True)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--raw',type=Path,default=Path(os.environ.get('BRAIN_SCALING_ROOT',str(Path(__file__).resolve().parent)))/'data/raw')
    ap.add_argument('--workers',type=int,default=8)
    ap.add_argument('--fixed',action='store_true',help='Run only the volume-independent 3.2 m/s ceiling sensitivity')
    ap.add_argument('--main-only',action='store_true',help='Run only the main 6 conditions (skip fixed ceiling)')
    args=ap.parse_args()
    items=list(matrices(args.raw))
    if not args.fixed:
        run_batch(items,CONDS,OUT/'runs.csv',args.workers)
    if not args.main_only:
        run_batch(items,FIXED_CONDS,OUT/'fixed_runs.csv',args.workers)
if __name__=='__main__':main()

