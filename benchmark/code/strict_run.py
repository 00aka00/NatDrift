"""Chronological equal-budget audit on the prepared three-period tables.
Run from code: python strict_run.py --jobs 8
No selector sees final test scores. strict_report.py reconstructs all comparisons.
"""
from pathlib import Path
import os
for t in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[t]='1'
import argparse, hashlib, json, platform, time, zlib, tempfile, copy
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import scipy, sklearn
from detectors import Context, DETECTORS
from history import HISTORY
from injections import EDIT
from repairs import Divide, _divided, _unequal, clock_columns
from target_masks import binary, row_loss

ROOT=Path(__file__).resolve().parents[1]
N=100
F=15
CAL=24
SELECT=18
TEST=24
GAP=2
METHODS=list(DETECTORS)+list(HISTORY)
WEIGHTED=[k for k in DETECTORS if k not in ('BBSD','IForest','C2ST_RF','C2ST_GBDT')]
ALL=METHODS+['weighted_'+k for k in WEIGHTED]+['shuffled_'+k for k in HISTORY]
SOURCE=['strict_run.py','target_masks.py','detectors.py','history.py','injections.py','repairs.py','clock_columns.json']


def fingerprint(data):
    h=hashlib.sha256()
    for p in [Path(__file__).with_name(f) for f in SOURCE]+[data]:
        h.update(p.name.encode()); h.update(p.read_bytes())
    h.update(repr((np.__version__,sklearn.__version__,scipy.__version__,platform.python_version())).encode())
    return h.hexdigest()


def rng(key,*labels):
    return np.random.default_rng(zlib.crc32('|'.join(map(str,('equal-chronological-1',key,*labels))).encode()))


def valid(seg,start,stop):
    """Disjoint complete blocks. Exclude any internal change of segment ID."""
    b=np.arange(start,start+((stop-start)//N)*N).reshape(-1,N)
    return b[(np.diff(seg[b],axis=1)==0).all(1)]


def spread(b,k):
    if len(b)<k:
        raise ValueError(f'Only {len(b)} disjoint blocks available, need {k}')
    return b[np.linspace(0,len(b)-1,k).round().astype(int)]


def plan(seg,lengths):
    a,b,c=np.cumsum(lengths)
    p1=valid(seg,0,a)
    p2=valid(seg,a,b)
    p3=valid(seg,b,c)
    need=F+CAL+SELECT+TEST+3*GAP
    if len(p2)<need: raise ValueError((len(p2),need))
    extra=(len(p2)-need)//3
    left=F+GAP
    cal=spread(p2[left:left+CAL+extra],CAL)
    left+=CAL+extra+GAP
    choice=spread(p2[left:left+SELECT+extra],SELECT)
    left+=SELECT+extra+GAP
    stages=dict(past_fit=p1[:F],past_clean=p1[-F:],fit=p2[:F],cal=cal,select=choice,test=spread(p2[left:],TEST),later=spread(p3,TEST))
    assert all(x.max()<y.min() for x,y in zip(list(stages.values()),list(stages.values())[1:]))
    for x,y in (('fit','cal'),('cal','select'),('select','test')):
        assert stages[y].min()-stages[x].max()>N*GAP
    return stages


def encode(z,train):
    """Learn feature retention, levels, target rule and imputations only on train.
    The prepared column schema and source row order are fixed benchmark inputs.
    """
    keep=[]; cat=[]; columns=[]
    for i,col in enumerate(z['cols']):
        v=z['x'+str(i)].astype(float)
        v[~np.isfinite(v)]=np.nan
        old=v[train]
        if np.isfinite(old).mean()<.5:continue
        iscat=not (z['numeric'][i] and np.unique(old[np.isfinite(old)]).size>12)
        if iscat:
            v=np.where(np.isfinite(v),v,-9.e15)
            levels,first,counts=np.unique(v[train],return_counts=True,return_index=True)
            top=levels[np.lexsort((first,-counts))[:20]]
            new=np.full(len(v),float(len(top)))
            for j,level in enumerate(top):new[v==level]=j
            v=new
        if np.unique(v[train][np.isfinite(v[train])]).size<2:continue
        keep.append(str(col)); cat.append(iscat); columns.append(v)
    X=np.column_stack(columns)
    y=binary(z['y'][train],z['y'],z['y_numeric']) if 'y' in z else np.full(len(X),np.nan)
    return X,np.array(cat),keep,y


def build(z,fit,extras=True):
    rows=fit.ravel()
    X,cat,cols,y=encode(z,rows)
    ctx=Context(X[rows],cat,y[rows])
    X=ctx.fill(X)
    R=X[rows]
    ctx.pool=R
    ctx.pool_y=y[rows]
    ctx.past=R.reshape(F,N,-1)
    assert len(R)==1500 and np.array_equal(R,ctx.past.reshape(R.shape))
    main={**DETECTORS,**_unequal(),**HISTORY}
    fs=[(name,fn,ctx) for name,fn in main.items()]
    if extras:
        view=Divide(ctx)
        funcs=_divided(view)
        funcs.update({k:f for k,f in _unequal().items() if k in ('MMD','Energy','kNN','C2ST_LR')})
        def wasserstein(ref,C,wctx):
            q=(np.arange(len(C))+.5)/len(C)
            vals=[]
            for j,is_cat in enumerate(cat):
                if is_cat:
                    v=ctx.levels[j]
                    d=.5*np.abs((ref[:,[j]]==v).mean(0)-(C[:,[j]]==v).mean(0)).sum()
                else:d=np.abs(np.quantile(ref[:,j],q)-np.sort(C[:,j])).mean()/ctx.sd[j]
                vals.append(d/np.sqrt(view.D[j]))
            return np.mean(vals)
        funcs['Wasserstein']=wasserstein
        fs.extend(('weighted_'+k,funcs[k],view.ctx) for k in WEIGHTED)
        # Fully rebuild all seven block baselines, including the centre, on the same permuted rows.
        shuffled=copy.copy(ctx)
        shuffled.history={}
        shuffled.past=np.random.default_rng(0).permutation(R).reshape(ctx.past.shape)
        fs.extend(('shuffled_'+k,f,shuffled) for k,f in HISTORY.items())
        assert [k for k,f,c in fs]==ALL
    def score(C):
        return np.array([np.nan if k=='BBSD' and ctx.label_model is None else fn(R,C,c) for k,fn,c in fs])
    return X,y,ctx,score,cols


def windows(stages,key):
    w={}
    for stage in ('cal','select','test','later'):
        b=stages[stage]
        w[stage+'_c']=b
        w[stage+'_r']=rng(key,stage,'rows').permutation(b.ravel()).reshape(b.shape)
    return w


def evaluate(z,key,verbose=False):
    stages=plan(z['seg'],z['lengths'])
    out={'index_'+n:v for n,v in stages.items()}
    out['lengths']=z['lengths']
    w=windows(stages,key)
    # Only the earlier contrast uses P1. Its later group equals the P2 fitting rows.
    prev,_,_,old,_=build(z,stages['past_fit'],False)
    for label,idx in [('past_clean',stages['past_clean']),('past_later',stages['fit'])]:
        out[label]=np.stack([old(prev[b]) for b in idx])
    del old,prev
    X,y,ctx,score,cols=build(z,stages['fit'])
    out['cols']=np.asarray(cols)
    out['clock']=clock_columns(key,cols)[0]
    out['observed_fit']=np.isfinite(y[stages['fit']]).sum()
    out['names']=np.array(ALL)
    out['has_model']=np.array(ctx.label_model is not None)
    assignments=[(name,i) for name in EDIT for i in range(3)]
    assert len(assignments)==SELECT
    for stage in ('cal','select','test','later'):
        edits=[assignments[j] for j in rng(key,stage,'assignment').permutation(SELECT)]
        if stage in ('select','test'):out['edits_'+stage]=np.array([f'{e}-{s}' for e,s in edits])
        for mode in ('c','r'):
            k=stage+'_'+mode
            ids=w[k]
            out['index_'+k]=ids
            out[k]=np.stack([score(X[t]) for t in ids])
            if mode=='c' and stage in ('cal','test','later'):
                rows=ids.ravel()
                loss=row_loss(ctx,X[rows],y[rows]).reshape(ids.shape)
                out['nlabel_'+stage]=np.isfinite(y[rows]).reshape(ids.shape).sum(1)
                out['loss_sum_'+stage]=np.nansum(loss,axis=1) if ctx.label_model is not None else np.full(len(ids),np.nan)
            if stage in ('select','test'):
                # Pair the edit, its severity and RNG across both arrangements.
                out[k+'_edit']=np.stack([score(EDIT[e](X[ids[j]],ctx,s,rng(key,stage,'edit',j))) for j,(e,s) in enumerate(edits)])
            if verbose:print(key,k,round(time.time()-BEGIN,2),flush=True)
    for label in ['past_later','past_clean',*w,*[k+'_edit' for k in w if k.startswith(('test','select'))]]:
        d=out[label]
        assert np.isfinite(np.delete(d,METHODS.index('BBSD'),axis=1)).all(),(key,label)
    return out


def task(args):
    global BEGIN
    BEGIN=time.time()
    root,folder,key,verbose=args
    data=root/'data'/'periods'/(key+'.npz')
    target=folder/(key+'.npz')
    version=fingerprint(data)
    if target.is_file():
        try:
            with np.load(target,allow_pickle=False) as saved:
                if saved['version'].item()==version and all(k in saved.files for k in ('later_r','test_c_edit','loss_sum_later')):
                    for k in saved.files:_=saved[k]
                    return key,'cached'
        except Exception:pass
    with np.load(data,allow_pickle=False) as raw:
        z={k:raw[k] for k in raw.files}
    result=evaluate(z,key,verbose)
    assert version==fingerprint(data)
    with tempfile.NamedTemporaryFile(dir=folder,suffix='.tmp',delete=False) as tmp:
        np.savez_compressed(tmp,version=version,**result)
    os.replace(tmp.name,target)
    return key,round(time.time()-BEGIN,2)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--out',type=Path)
    p.add_argument('--jobs',type=int,default=1)
    p.add_argument('--tables',default='all')
    p.add_argument('--verbose',action='store_true')
    a=p.parse_args()
    keys=(a.root/'notes/registered_tables.txt').read_text().split()
    if a.tables!='all': keys=a.tables.split(',')
    assert len(keys)==len(set(keys))
    out=a.out or a.root/'results_strict'
    out.mkdir(exist_ok=True,parents=True)
    jobs=[(a.root,out,k,a.verbose) for k in keys]
    if a.jobs==1:
        for job in jobs:print(task(job),flush=True)
    else:
        with ProcessPoolExecutor(max_workers=a.jobs) as pool:
            run={pool.submit(task,q):q[2] for q in jobs}
            for i,job in enumerate(as_completed(run)):
                try:print(i+1,job.result(),time.ctime(),flush=True)
                except Exception:
                    import traceback
                    print('FAILED',run[job],flush=True)
                    traceback.print_exc()
    assert all((out/(key+'.npz')).exists() for key in keys)
