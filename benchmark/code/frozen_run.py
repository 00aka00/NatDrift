"""Whole-period holdout. Use P1 for fitting, scaling and selection. P2 and P3 are test-only.
python frozen_run.py --jobs 8 [--batch]  # from code/
"""
from strict_run import (ROOT, N, F, CAL, SELECT, GAP, valid, spread, windows, rng,
                        build, EDIT, ALL, METHODS, fingerprint, clock_columns, row_loss)
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import os, argparse, tempfile, time, hashlib


def plan(seg,lengths):
    a,b,c=np.cumsum(lengths)
    p1=valid(seg,0,a)
    n=F+CAL+SELECT+GAP*2
    if len(p1)<n:raise ValueError(len(p1))
    end=F+GAP+CAL+(len(p1)-n)//2
    st=dict(fit=p1[:F],cal=spread(p1[F+GAP:end],CAL),
            select=spread(p1[end+GAP:],SELECT),test=spread(valid(seg,a,b),SELECT),
            later=spread(valid(seg,b,c),SELECT))
    assert all(x.max()<y.min() for x,y in zip(list(st.values()),list(st.values())[1:]))
    assert st['cal'].min()-st['fit'].max()>N*GAP and st['select'].min()-st['cal'].max()>N*GAP
    assert st['select'].max()<a<=st['test'].min()<=st['test'].max()<b<=st['later'].min()
    return st


def version(path):
    return hashlib.sha256(fingerprint(path).encode()+Path(__file__).read_bytes()).hexdigest()


def run(z,key):
    st=plan(z['seg'],z['lengths'])
    wk='whole-period-'+key
    w=windows(st,wk)
    # Fit on P1 alone. Nothing from P2 or P3 may affect preprocessing or the choice of detector.
    X,y,ctx,score,cols=build(z,st['fit'])
    data={'index_'+k:v for k,v in {**st,**w}.items()}
    data.update(lengths=z['lengths'],names=np.array(ALL),cols=np.array(cols),
                clock=clock_columns(key,cols)[0],observed_fit=np.isfinite(y[st['fit']]).sum(),
                has_model=np.array(ctx.label_model is not None))
    grid=[(e,i) for e in EDIT for i in range(3)]
    for stage in ('cal','select','test','later'):
        edits=[grid[j] for j in rng(wk,stage,'assignment').permutation(SELECT)]
        if stage in ('select','test'):data['edits_'+stage]=np.array([f'{e}-{s}' for e,s in edits])
        for mode in ('c','r'):
            k=stage+'_'+mode
            rows=w[k]
            data[k]=np.stack([score(X[g]) for g in rows])
            if mode=='c' and stage in ('cal','test','later'):
                ix=rows.ravel()
                loss=row_loss(ctx,X[ix],y[ix]).reshape(rows.shape)
                data['nlabel_'+stage]=np.isfinite(y[rows]).sum(1)
                data['loss_sum_'+stage]=np.nansum(loss,axis=1) if ctx.label_model is not None else np.full(len(rows),np.nan)
            if stage in ('select','test'):
                assert len(rows)==len(edits)
                data[k+'_edit']=np.stack([score(EDIT[e](X[rows[j]],ctx,s,rng(wk,stage,'edit',j))) for j,(e,s) in enumerate(edits)])
            for label in (k,k+'_edit'):
                if label in data:
                    assert np.isfinite(np.delete(data[label],METHODS.index('BBSD'),axis=1)).all(),(key,label)
    return data


def task(root,out,key):
    start=time.time()
    path=root/'data/periods'/(key+'.npz')
    target=out/(key+'.npz')
    v=version(path)
    if target.exists():
        try:
            with np.load(target,allow_pickle=False) as f:
                if f['version'].item()==v and all(t in f.files for t in ('later_r','test_r_edit','loss_sum_later')):
                    for t in f.files:_=f[t]
                    return key,'cached'
        except Exception:pass
    with np.load(path,allow_pickle=False) as raw:
        z={k:raw[k] for k in raw.files}
    result=run(z,key)
    assert version(path)==v
    with tempfile.NamedTemporaryFile(dir=out,suffix='.tmp',delete=False) as tmp:
        np.savez_compressed(tmp,version=v,**result)
    os.replace(tmp.name,target)
    return key,round(time.time()-start,2)


def init(batch):
    if batch:
        from strict_batch import install
        install()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--out',type=Path)
    p.add_argument('--batch',action='store_true')
    p.add_argument('--jobs',type=int,default=1)
    p.add_argument('--tables',default='all')
    a=p.parse_args()
    keys=(a.root/'notes/registered_tables.txt').read_text().split() if a.tables=='all' else a.tables.split(',')
    assert len(keys)==len(set(keys))
    out=a.out or a.root/'results_frozen'
    out.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(max_workers=a.jobs,initializer=init,initargs=(a.batch,)) as pool:
        tasks=[pool.submit(task,a.root,out,k) for k in keys]
        for i,j in enumerate(as_completed(tasks)):
            print(i+1,j.result(),time.ctime(),flush=True)
