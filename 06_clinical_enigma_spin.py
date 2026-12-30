"""Reproduce the human spatial analysis and compare with unmodified structural weights."""
import os
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform, cdist
from scipy.sparse.csgraph import shortest_path
from scipy.optimize import linear_sum_assignment
from statsmodels.stats.multitest import multipletests
from mesh_utils import vertices

HERE=Path(__file__).resolve().parent
OUT=HERE/'results'
OUT.mkdir(parents=True,exist_ok=True)
ap=argparse.ArgumentParser()
ap.add_argument('--raw',type=Path,default=Path(os.environ.get('BRAIN_SCALING_ROOT',str(Path(__file__).resolve().parent)))/'data/raw')
hd=ap.parse_args().raw/'human_enigma'
a,b=[vertices(hd/('conte69_32k_'+s+'.gii')) for s in ['lh','rh']]
v=np.vstack([a,b])
aparc=pd.read_csv(hd/'aparc_conte69.csv',header=None)[0].values
valid=[k for k in np.unique(aparc[:len(a)]) if k not in (0,4)]+[k for k in np.unique(aparc[len(a):]) if k not in (0,39)]
assert len(valid)==68
C=np.array([v[aparc==k].mean(0) for k in valid])
D=squareform(pdist(C))
W=np.maximum(np.nan_to_num(pd.read_csv(hd/'strucMatrix_ctx.csv',header=None).values,nan=0.),0.)
W=.5*(W+W.T)
np.fill_diagonal(W,0)
speed=1.5+(3.2*1350**.18-1.5)*W/(W.max()+1e-12)
T=shortest_path(np.where(W>0,D/speed,np.inf),directed=False)
def normalize(x):
    np.fill_diagonal(x,0)
    return x/x.sum(1,keepdims=True)
models={'fast':normalize(W/np.maximum(T,.5)),'geo':normalize(np.exp(-D/np.median(D))),'SC':normalize(W.copy())}
labels=pd.read_csv(hd/'strucLabels_ctx.csv',header=None).values.ravel()
files=['asd_meta-analysis','mddadult','tlemtsl','allepi','scz','22q','ocdadults']
names=['ASD','MDD','TLE','Epilepsy','SCZ','22q11.2','OCD']
A=[]
for f in files:
    df=pd.read_csv(hd/(f+'_case-controls_CortThick.csv'))
    assert np.array_equal(df.Structure.values,labels),f
    A.append(-df.d_icv.values)
A=np.stack(A,axis=0)
def spins(n=1000):
    rng=np.random.default_rng(42)
    centers=[]
    for z in (C[:34],C[34:]):
        z=z-z.mean(0);centers.append(z/np.linalg.norm(z,axis=1,keepdims=True))
    near=[];unique=[]
    for _ in range(n):
        q,r=np.linalg.qr(rng.normal(size=(3,3)));q=q@np.diag(np.sign(np.diag(r)))
        if np.linalg.det(q)<0:q[:,0]*=-1
        qr=q.copy();qr[0,1:]*=-1;qr[1:,0]*=-1
        dd=[cdist(u@rot.T,u) for u,rot in zip(centers,(q,qr))]
        near.append(np.concatenate([d.argmin(1)+34*k for k,d in enumerate(dd)]))
        unique.append(np.concatenate([linear_sum_assignment(d)[1]+34*k for k,d in enumerate(dd)]))
    return np.array(near),np.array(unique)
def corr(x,y):
    x=x-x.mean(-1,keepdims=True);y=y-y.mean(-1,keepdims=True)
    return (x*y).sum(-1)/np.sqrt((x*x).sum(-1)*(y*y).sum(-1))
rows=[]
for method,perms in zip(['nearest','bijective'],spins()):
    X=np.vstack([A[None,:,:],A[:,perms].transpose(1,0,2)])
    rr={k:corr(X,X@w.T) for k,w in models.items()}
    for control in ['geo','SC']:
        d=rr['fast']-rr[control]
        d=np.column_stack([d,d.mean(1)])
        p=((d[1:]>=d[0]).sum(0)+1)/len(d)
        adj=multipletests(p[:-1],method='holm')[1]
        for j,nm in enumerate(names+['mean']):
            ar=[v[0,j] if j<7 else v[0].mean() for v in rr.values()]
            rows.append([method,control,nm]+ar+[d[0,j],d[1:,j].mean(),p[j],adj[j] if j<7 else np.nan])
df=pd.DataFrame(rows,columns='rotation comparator map fast geo SC delta null_mean p_spin holm7'.split())
df.to_csv(OUT/'clinical_spins.csv',index=False)
print(df.iloc[:8].round(5).to_string(index=False))
print(df[df['map']=='mean'].round(5).to_string(index=False))

s200_lab=hd/'schaefer_200_conte69.csv'
s200_sc=hd/'strucMatrix_ctx_schaefer_200.csv'
if s200_lab.exists() and s200_sc.exists():
    lab200=pd.read_csv(s200_lab,header=None)[0].values
    C200=np.array([v[lab200==k].mean(0) for k in range(1,201)])
    D200=squareform(pdist(C200))
    W200=np.maximum(np.nan_to_num(pd.read_csv(s200_sc,header=None).values,nan=0.),0.)
    W200=.5*(W200+W200.T); np.fill_diagonal(W200,0.)
    iu200=np.triu_indices(200,k=1)
    # 10-NN cortical manifold path at 1.5 m/s vs variable-speed structural path
    D_knn=np.full((200,200),np.inf); np.fill_diagonal(D_knn,0.)
    for i in range(200):
        for j in np.argsort(D200[i])[1:11]:
            D_knn[i,j]=D_knn[j,i]=min(D_knn[i,j],D200[i,j])
    t_geo=shortest_path(D_knn,directed=False)[iu200]/1.5
    v200=1.5+(3.2*1350**.18-1.5)*W200/(W200.max()+1e-12)
    t_sc=shortest_path(np.where(W200>0,D200/v200,np.inf),directed=False)[iu200]
    m_g=float(np.mean(t_geo[np.isfinite(t_geo)]))
    m_s=float(np.mean(t_sc[np.isfinite(t_sc)]))
    print(f'\nHCP-200 travel time: geometry={m_g:.2f} ms -> expressway={m_s:.2f} ms ({m_g/m_s:.2f}x speedup)')
