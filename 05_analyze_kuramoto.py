"""Species-level analyses. No seed-level pseudoreplication."""
from pathlib import Path
import numpy as np,pandas as pd
from scipy import stats, optimize
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
OUT=Path(__file__).resolve().parent/'results'
a=pd.read_csv(OUT/'runs.csv')
assert len(a)==4080 and not a.isna().any().any()
p=a.pivot(index=['Name','Order','BR','seed'],columns='condition',values='R')
assert p.shape==(680,6) and not p.isna().any().any() and p.min().min()>0
assert (p.groupby('Name').size()==20).all()
v=a.drop_duplicates(['Name','condition']).pivot(index='Name',columns='condition',values='mean_v_m_s')
for k in [25,50,75]: assert np.allclose(v['slow'+str(k)]/v.intact,1-k/100.)
x=p[['intact']].copy()
main=['gain75','edge5','slow25','slow50','slow75']
for k in main:
    x['abs_'+k]=p.intact-p[k]
    x[k]=100*x['abs_'+k]/p.intact
for k in ['gain75','slow25','slow50','slow75']:
    for s in ['','abs_']:x[s+k+'_gap']=x[s+k]-x[s+'edge5']
x.to_csv(OUT/'paired_changes.csv')
group=x.groupby(['Name','Order','BR'])
s=group.mean().join(group.sem().add_suffix('_se')).reset_index().sort_values('BR')
s['logV']=np.log10(s.BR)
s.to_csv(OUT/'species.csv',index=False)
raw=pd.read_csv(OUT/'mami_species_metrics.csv').set_index('Name')
def phylo(d,y):
    # Nonhuman subset only. Match the taxonomic proxy in project script 03.
    z=raw.loc[d.Name]
    div=np.full((len(z),len(z)),95.)
    for label,age in [('SuperOrder',82),('Order',65),('Family',30),('Genus',12)]:
        val=z[label].to_numpy()
        div[val[:,None]==val[None,:]]=age
    np.fill_diagonal(div,0)
    C=1-div/160.
    X=sm.add_constant(d.logV.to_numpy())
    def fit(lam):
        cov=lam*C+(1-lam)*np.eye(len(z))
        return sm.GLS(y,X,sigma=cov).fit()
    l=optimize.minimize_scalar(lambda z:-fit(z).llf,bounds=(0,.999),method='bounded').x
    f=fit(l)
    return f.params[1],f.pvalues[1],l
rows=[]
for subset,d in [('all',s),('MaMI',s[~s.Name.str.startswith('Human')])]:
    for k in list(x.columns):
        y=d[k].to_numpy()
        l=stats.linregress(d.logV,y)
        r,pv=stats.spearmanr(d.logV,y)
        h=sm.OLS(y,sm.add_constant(d.logV)).fit(cov_type='HC3',use_t=True)
        adj=sm.OLS(y,sm.add_constant(d[['logV','intact']])).fit(cov_type='HC3',use_t=True)
        phy=phylo(d,y) if subset=='MaMI' else [np.nan]*3
        rows.append([subset,k,len(d),l.rvalue,l.pvalue,l.slope,*h.conf_int().loc['logV'],h.pvalues.logV,r,pv,adj.params.logV,adj.pvalues.logV,*phy])
tab=pd.DataFrame(rows,columns='subset outcome n r p slope lo_HC3 hi_HC3 p_HC3 rho p_spearman b_adjusted p_adjusted pgls_b pgls_p lambda'.split())
for subset in ['all','MaMI']:
    mask=(tab.subset==subset)&tab.outcome.isin(['slow25','slow50','slow75'])
    tab.loc[mask,'p_Holm']=multipletests(tab.loc[mask,'p'],method='holm')[1]
tab.to_csv(OUT/'statistics.csv',index=False)
print(tab[tab.outcome.isin(main+['gain75_gap','abs_slow50','abs_slow25','abs_slow75'])].to_string(index=False,float_format=lambda x:'%.4g'%x))
old_path=OUT/'archived_means.csv'
if old_path.exists():
    old=pd.read_csv(old_path)
    for k in ['drop_vel_pct','drop_edge_pct','gap']:
        old['gap']=old.drop_vel_pct-old.drop_edge_pct
        print(k,stats.linregress(old.log10_BR,old[k])[:4])
    print('old vs new',stats.pearsonr(old.drop_vel_pct,s.set_index('Name').loc[old.Name].gain75))
print('R relative',s.groupby(s.BR>=100).mean(numeric_only=True)[['intact','slow25','slow50','slow75']])

fixed_path=OUT/'fixed_runs.csv'
if fixed_path.exists():
    f=pd.read_csv(fixed_path)
    assert len(f)==2720
    u=f.pivot(index=['Name','Order','BR','seed'],columns='condition',values='R')
    assert u.shape==(680,4) and not u.isna().any().any() and u.min().min()>0
    fixed=100*(1-u.div(u.fixed_intact,axis=0))
    fixed=fixed.groupby('Name').mean()
    fixed.to_csv(OUT/'fixed_species.csv')
    rows=[]
    for k in ['fixed_slow25','fixed_slow50','fixed_slow75']:
        value=fixed.loc[s.Name,k].values
        for label,limit in [('all',1e4),('MaMI',1e4)]:
            keep=~s.Name.str.startswith('Human') if label=='MaMI' else s.BR<limit
            r=stats.linregress(s.logV[keep],value[keep])
            rows.append([label,k,r.slope,r.rvalue,r.pvalue])
    tab2=pd.DataFrame(rows,columns='subset condition slope r p'.split())
    tab2.to_csv(OUT/'fixed_statistics.csv',index=False)
    print(tab2.to_string(index=False))

d=p.groupby('Name').mean()
template=s[['Name','Order','BR']].copy()
template['log10_BR']=np.log10(template['BR'])
template=template.set_index('Name')
for var,col in zip(['intact','gain75','edge5'],['R_intact','R_vel_loss','R_edge_only']):template[col]=d[var]
for var,col in zip(['gain75','edge5'],['vel','edge']):
    template['drop_'+col+'_pct']=s.set_index('Name')[var]
    template['drop_'+col+'_sem']=s.set_index('Name')[var+'_se']
template.to_csv(OUT/'new_means.csv')
print('ranges:',s[['gain75','edge5','slow25','slow50','slow75']].agg(['min','max']).to_string())
print(stats.pearsonr(s.intact,s.logV))

