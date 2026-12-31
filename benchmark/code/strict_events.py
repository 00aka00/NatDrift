"""Calibration and event-window alarm rates. python strict_events.py [--run --jobs 3]
Without --run, derive the full report from released window scores, including the eight
sources whose records cannot be distributed. --run recomputes locally available tables.
"""
from strict_run import (ROOT, ALL, WEIGHTED, plan as chronological, valid, spread, windows, build, fingerprint,
                        ProcessPoolExecutor,as_completed, Path, np, argparse, json,
                        time, os, tempfile)
from strict_report import DIV, level, ensemble, summarize, auc
from strict_batch import install
import pandas as pd, hashlib

def plan(seg,lengths):
    # No detector is selected on the event sample. Keep the original staging
    # whenever possible. On a short table reduce only the unused selection gap.
    a,b,c=np.cumsum(lengths)
    p=valid(seg,a,b)
    if len(p)>=87:
        return chronological(seg,lengths)
    if len(p)<67:raise ValueError('Not enough space for two gaps and 63 sampled blocks')
    return dict(fit=p[:15],cal=p[17:41],test=p[-24:],later=spread(valid(seg,b,c),24),select=p[43:-26])


def version(data):
    return hashlib.sha256(fingerprint(data).encode()+Path(__file__).read_bytes()).hexdigest()

def task(path,key,out):
    begin=time.time()
    f=path/(key+'.npz')
    target=out/(key+'.npz')
    schema=version(f)
    if target.exists():
        try:
            with np.load(target,allow_pickle=False) as a:
                if a['version'].item()==schema and all(k in a for k in ('cal_c','cal_r','test_c','later_c')):
                    for k in a.files:_=a[k]
                    return key,'cached'
        except Exception:pass
    with np.load(f,allow_pickle=False) as z:
        st=plan(z['seg'],z['lengths'])
        X,y,ctx,score,cols=build(z,st['fit'])
    ids=windows(st,'events-'+key)
    data={'names':np.array(ALL),'version':schema,'index_fit':st['fit']}
    for k in ('cal_c','cal_r','test_c','later_c'):
        data['index_'+k]=ids[k]
        data[k]=np.stack([score(X[b]) for b in ids[k]])
        assert np.isfinite(np.delete(data[k],ALL.index('BBSD'),axis=1)).all()
    assert version(f)==schema
    with tempfile.NamedTemporaryFile(dir=out,suffix='.tmp',delete=False) as tmp:
        np.savez_compressed(tmp,**data)
    os.replace(tmp.name,target)
    return key,round(time.time()-begin,1)


def report(root,out,dest,info):
    rows=[]
    for key in sorted(info):
        f=root/'data/events'/(key+'.npz')
        with np.load(out/(key+'.npz'),allow_pickle=False) as z:
            assert list(z['names'])==ALL
            if f.exists():
                assert z['version'].item()==version(f)
                with np.load(f) as u:
                    st=plan(u['seg'],u['lengths'])
                    ids=windows(st,'events-'+key)
                np.testing.assert_equal(z['index_fit'],st['fit'])
                for t in ('cal_c','cal_r','test_c','later_c'):
                    np.testing.assert_equal(z['index_'+t],ids[t])
            np.testing.assert_equal(z['index_cal_c'].ravel(),np.sort(z['index_cal_r'].ravel()))
            stages=[z['index_'+t] for t in ('fit','cal_c','test_c','later_c')]
            assert all(u.max()<v.min() for u,v in zip(stages,stages[1:]))
            row={'table':key,'event':info[key]['kind']}
            for tag,cols in [('plain',WEIGHTED),('weighted',DIV)]:
                for mode in ('r','c'):
                    cal=z['cal_'+mode]
                    cut=level(ensemble(cal,cal,cols))
                    x,y=[ensemble(z[group+'_c'],cal,cols) for group in ('test','later')]
                    p=tag+'_'+mode+'_'
                    row[p+'auc']=float(auc(x,y))
                    row[p+'reference']=np.mean(x>cut)
                    row[p+'event']=np.mean(y>cut)
                    row[p+'first']=int(y[0]>cut)
                    row[p+'gap']=row[p+'event']-row[p+'reference']
                row[tag+'_ref_reduction']=row[tag+'_r_reference']-row[tag+'_c_reference']
                row[tag+'_event_reduction']=row[tag+'_r_event']-row[tag+'_c_event']
            rows.append(row)
    dest.mkdir(exist_ok=True,parents=True)
    S=pd.DataFrame(rows).set_index('table')
    assert len(S)==15
    S.to_csv(dest/'strict_events.csv')
    agg={}
    for tag,d in [('all',S),*list(S.groupby('event'))]:
        agg[tag]={k:summarize(d[k]) for k in S if k!='event'}
        print(tag,len(d),d.filter(regex='^plain_[rc]_(reference|event|gap|first)$').mean().round(4).to_dict())
    (dest/'strict_events.json').write_text(json.dumps(agg,indent=2,allow_nan=False),encoding='utf8')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--results',type=Path)
    p.add_argument('--out',type=Path)
    p.add_argument('--run',action='store_true')
    p.add_argument('--jobs',type=int,default=1)
    a=p.parse_args()
    path=a.root/'data/events'
    info=json.loads((path/'events.txt').read_text())
    output=a.results or a.root/'results_strict_events'
    if a.run:
        output.mkdir(exist_ok=True,parents=True)
        with ProcessPoolExecutor(max_workers=a.jobs,initializer=install) as pool:
            tasks=[pool.submit(task,path,k,output) for k in sorted(info) if (path/(k+'.npz')).exists()]
            for i,t in enumerate(as_completed(tasks)):print(i+1,t.result(),time.ctime(),flush=True)
    report(a.root,output,a.out or a.root/'tables',info)
