"""Paired comparisons and bootstrap intervals from the saved window scores.

    python paired.py <benchmark folder>

Output is written next to this script.
"""
import sys, json, os
from pathlib import Path
for name in ("MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[name]="1"
sys.dont_write_bytecode=True
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

base=Path(sys.argv[1]).resolve()
out=Path(__file__).resolve().parent
sys.path.insert(0,str(base/"code"))
from strict_run import encode, METHODS
from repairs import column_effects
tables=(base/"notes/registered_tables.txt").read_text().split()
N=len(tables)
assert N==len(set(tables))==67 and len(METHODS)==23
draw=np.random.default_rng(0).integers(0,N,(10000,N))
counts=np.vstack([np.ones(N)]+[np.bincount(d,minlength=N) for d in draw])
summary=[]

def record(split,label,values):
    assert values.shape==(10001,) and np.isfinite(values).all()
    lo,hi=np.percentile(values[1:],[2.5,97.5])
    summary.append((split,label,values[0],lo,hi))
    print(f"{split} {label:23s} {values[0]:+.5f} [{lo:+.5f}, {hi:+.5f}]",flush=True)

def mean(x):
    return (counts @ np.asarray(x))/N

def centered_ranks(x):
    t=rankdata(x,axis=1)
    t-=t.mean(axis=1,keepdims=True)
    return t/np.linalg.norm(t,axis=1,keepdims=True)

def corr(x,y):
    # Average ranks for ties, reranked within each bootstrap draw.
    def ranks(a):
        a=np.asarray(a)
        return centered_ranks(np.vstack([a,a[draw]]))
    ans=(ranks(x)*ranks(y)).sum(axis=1)
    assert abs(ans[0]-spearmanr(x,y).statistic)<1e-12
    return ans

def auc(x,y):
    # AUROC from rank sums, with ties.
    m,n=len(x),len(y)
    ranks=rankdata(np.concatenate([x,y],axis=0),axis=0)
    return (ranks[m:].sum(axis=0)-n*(n+1)/2)/(m*n)

def model(source,fit,cols):
    # Design effects from the fitting rows only.
    fields=('cols','numeric')
    z={k:source[k] for k in fields}
    for j in range(len(z['cols'])):
        k='x'+str(j)
        z[k]=source[k][fit.ravel()]
    x,cat,kept,_=encode(z,np.arange(fit.size))
    assert list(kept)==list(cols)
    x=np.where(np.isnan(x),np.nanmedian(x,axis=0),x)
    D=column_effects(x.reshape(15,100,-1),cat)
    if 'hour' in kept and '昼夜' in kept:
        print('Japanese crash records, design effect for hour',float(D[kept.index('hour')]),flush=True)
    # Same lower bound as in S14 and S17.
    D=D[np.isfinite(D)]
    D=np.maximum(D,.1*np.median(D))
    assert (D>0).all()
    rms=np.sqrt(np.mean(D**2))
    return rms/D.mean(),rms*np.sqrt(np.mean(D**(-2)))

def row(split,key,perf):
    with np.load(base/('results_'+split)/(key+'.npz')) as z:
        idx=[z['index_'+stage] for stage in ('fit','cal','select','test','later')]
        assert all(x.max()<y.min() for x,y in zip(idx,idx[1:]))
        assert idx[0].shape==(15,100)
        p1,p2,p3=z['lengths']
        if split=='frozen':
            assert idx[2].max()<p1<=idx[3].min()
            assert len(idx[3])==18
        else:
            assert idx[0].min()>=p1 and len(idx[3])==24
        assert idx[3].max()<p1+p2<=idx[4].min()
        for stage in ('cal','select','test','later'):
            x=z['index_'+stage+'_c'].ravel()
            y=z['index_'+stage+'_r'].ravel()
            assert len(np.unique(x))==len(x)
            np.testing.assert_array_equal(np.sort(x),np.sort(y))
        with np.load(base/'data'/'periods'/(key+'.npz')) as source:
            gain,ratio=model(source,idx[0],z['cols'])
        a=dict(table=key,bound=gain,ratio=ratio)
        names=list(z['names'])
        assert names[:23]==METHODS
        w=[j for j,k in enumerate(names) if k.startswith('weighted_')]
        p=[names.index(names[j][9:]) for j in w]
        assert len(p)==12
        cal={c:z['cal_'+c] for c in ('c','r')}
        for c in ('c','r'):
            clean=z['test_'+c]
            for kind in ('D','I'):
                k=c.upper()+kind
                pos=z['later_'+c] if kind=='D' else z['test_'+c+'_edit']
                raw=auc(clean,pos)
                np.testing.assert_allclose(raw,perf.loc[(key,k),names].to_numpy(),atol=1e-12,rtol=0,equal_nan=True)
                a['raw_'+k]=np.mean(raw[w]-raw[p])
                for t in ('c','r'):
                    def agg(j):
                        u=cal[t][:,j]
                        def scores(v):
                            return np.clip((v[:,j]-u.mean(0))/(u.std(0)+1e-9),-5,5).mean(axis=1)
                        return auc(scores(clean),scores(pos))
                    diff=agg(w)-agg(p)
                    a['cal_'+t+'_'+k]=diff
                    if t==c:
                        a['matched_'+k]=diff
                        r=perf.loc[(key,k)]
                        assert abs(r.weighted12-r.ens12-diff)<1e-12
        for scheme in ('raw','matched','cal_c','cal_r'):
            for kind in ('D','I'):
                a[scheme+'_gap_'+kind]=a[scheme+'_C'+kind]-a[scheme+'_R'+kind]
        return a

comparisons=[]
for split in ('strict','frozen'):
    read=lambda s:pd.read_csv(base/'tables'/(split+'_'+s+'.csv'),float_precision='round_trip')
    perf=read('auroc').set_index(['table','condition']).sort_index()
    study=read('tables').set_index('table').loc[tables]
    published=json.loads((base/'tables'/(split+'_stats.json')).read_text())
    assert perf.index.is_unique and study.index.is_unique and len(study)==67
    df=pd.DataFrame([row(split,k,perf) for k in tables]).set_index('table')
    for s,label in [('D','period_gap'),('I','edit_gap')]:
        np.testing.assert_allclose(df['matched_gap_'+s],study[label],atol=1e-12,rtol=0)
        for method in ('matched','raw','cal_c','cal_r'):
            col=method+'_gap_'+s
            record(split,col,mean(df[col]))
    record(split,'theory_bound_CD',corr(df.bound,df.matched_CD))
    record(split,'theory_ratio_D',corr(df.ratio,df.matched_gap_D))
    record(split,'theory_ratio_I',corr(df.ratio,df.matched_gap_I))
    # Fractional ranks per table. Recompute mean ranks and their Spearman
    # correlation in every paired resample, omitting unavailable BBSD scores.
    rank={}
    eligible=[c[9:] for c in perf.columns if c.startswith('weighted_')]
    assert len(eligible)==12
    subset={}
    for k in ('CD','RD','CI','RI'):
        m=perf.xs(k,level='condition').loc[tables,METHODS]
        r=m.rank(axis=1,pct=False,method='average').sub(1).div(m.count(axis=1)-1,axis=0)
        scores=(counts@r.fillna(0).to_numpy())/(counts@r.notna().to_numpy())
        rank[k]=centered_ranks(scores)
        values=m[eligible].rank(axis=1,method='average').to_numpy()
        assert np.isfinite(values).all()
        subset[k]=centered_ranks(counts@values/N)
        df['available_'+k]=m.count(axis=1)
        assert df['available_'+k].isin([22,23]).all()
    rho={}
    pairs={}
    for x,y in [('CD','RD'),('CD','CI'),('CD','RI'),('CI','RI'),('RD','RI'),('CI','RD')]:
        z=(rank[x]*rank[y]).sum(axis=1)
        pairs[x,y]=z
        if x=='CD':
            original=published['ranks']['23_'+y]
            np.testing.assert_allclose([z[0],*np.percentile(z[1:],[2.5,97.5])],[original[t] for t in ('rho','lo','hi')],atol=1e-10,rtol=0)
            rho[y]=z
        record(split,x+'_'+y,z)
    record(split,'CI_minus_RI',rho['CI']-rho['RI'])
    record(split,'RD_minus_RI',rho['RD']-rho['RI'])
    record(split,'RD_minus_CI',rho['RD']-rho['CI'])
    fixed_source=(pairs['CD','RD']+pairs['CI','RI'])/2
    fixed_windows=(pairs['CD','CI']+pairs['RD','RI'])/2
    record(split,'same_source',fixed_source)
    record(split,'same_windows',fixed_windows)
    record(split,'same_source_minus_windows',fixed_source-fixed_windows)
    record(split,'eligible12_CI_RI',(subset['CI']*subset['RI']).sum(axis=1))
    for k in ('CD_order','m23_injected_diff'):
        record(split,k,mean(study[k]))
    assert (study.m23_CV_choice!=study.m23_RV_choice).sum()==published['summary']['counts']['changed_23']
    example=study.loc['japan_npa_traffic_accidents']
    for g in ('CI','RI','CD','RD'):
        for what,col in [('plain','ens12'),('weighted','weighted12')]:
            assert abs(perf.loc[('japan_npa_traffic_accidents',g),col]-example[g+'_'+what])<1e-12
        print(split,'Japan',g,*(example[g+'_'+what] for what in ('plain','weighted','gain')))
    # Selected detector and its later AUROC, common candidate set.
    guides=['CV','RV']+(['past'] if split=='strict' else [])
    for k in tables:
        t=perf.loc[k]
        available=t.loc[guides,METHODS].notna().all(axis=0)
        for g in ('CV','RV'):
            best=t.loc[g,available.index[available]].idxmax()
            assert study.at[k,'m23_'+g+'_choice']==best
            assert abs(study.at[k,'m23_'+g]-t.at['CD',best])<1e-12
        history=METHODS[16:]
        diff=t.loc['CD',history].to_numpy()-t.loc['CD',['shuffled_'+m for m in history]].to_numpy()
        assert abs(diff.mean()-study.at[k,'CD_order'])<1e-12
    for c in ('CI','RI','CD','RD'):
        np.testing.assert_allclose(df['matched_'+c],study[c+'_gain'],atol=1e-12,rtol=0)
    rev=(df.matched_CI>1e-12)&(df.matched_CD>1e-12)&(df.matched_RI< -1e-12)&(df.matched_RD< -1e-12)
    assert rev.sum()==published['summary']['counts']['all_signs']
    df['all_signs']=rev
    df.to_csv(out/(split+'_by_table.csv'))
    # Individual gains of the 12 detectors.
    perf_gain={}
    for g in ['CI','RI','CD','RD']:
        v=perf.xs(g,level='condition').loc[tables]
        diff=v[['weighted_'+m for m in eligible]].to_numpy()-v[eligible].to_numpy()
        np.testing.assert_allclose(diff.mean(1),df['raw_'+g],atol=1e-12,rtol=0)
        perf_gain[g]=diff.mean(0)
    for j,m in enumerate(eligible):
        comparisons.append([split,m]+[perf_gain[g][j] for g in ['CI','RI','CD','RD']])
    print(split,'larger gain on consecutive injections',sum(perf_gain['CI']>perf_gain['RI']))
    for k in ['CI','RI','CD','RD']:
        record(split,'raw_'+k,mean(df['raw_'+k]))
pd.DataFrame(comparisons,columns=['split','detector','CI','RI','CD','RD']).to_csv(out/'by_detector.csv',index=False)

r=pd.read_csv(base/'tables'/'repairs.csv',index_col=['contrast','repair','table']).sort_index()
large=pd.read_csv(base/'tables'/'large_divide.csv',index_col='table').loc[tables]
for split,col in [('now','ri_average12'),('forward','average12')]:
    small=(r.loc[split,'divide'][col]-r.loc[split,'none'][col]).loc[tables]
    big=large[split+'_divide']-large[split+'_large']
    np.testing.assert_allclose(large[split+'_large'],r.loc[split,'large'][col].loc[tables],atol=1e-12,rtol=0)
    record(split,'small',mean(small))
    record(split,'large',mean(big))
    record(split,'difference',mean(big-small))
pd.DataFrame(summary,columns=['split','contrast','estimate','lo','hi']).to_csv(out/'estimates.csv',index=False)
