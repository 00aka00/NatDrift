"""Tests for missing labels, time separation and the result cache."""
from strict_run import *
from target_masks import binary, has_classes, window_loss
import periods as P
import bench,bench_cache
import frozen_run
import harm
import sys
from unittest.mock import patch


def label_test(root):
    t=np.array([0.,1.,np.nan,0.,1.,1.])
    y=binary(t,t,False)
    assert np.array_equal(y,t,equal_nan=True)
    assert np.isnan(binary([np.nan],[0,1],False)).all()
    assert not has_classes(np.array([np.nan,0.,np.nan]))
    v=binary(np.arange(20),[3.,19.,np.nan],True)
    assert np.array_equal(v,[0.,1.,np.nan],equal_nan=True)
    assert np.array_equal(window_loss(np.array([np.nan,.8,np.nan,np.nan]),[0,2],2),[.8,np.nan],equal_nan=True)
    assert np.isnan(window_loss(np.array([np.nan,.8]),[0],2,.9)[0])
    assert harm.valid_windows([np.zeros(9),np.ones(2),np.ones(2)]) is None
    from sklearn.ensemble import RandomForestClassifier
    r=np.random.default_rng(4)
    x=r.normal(size=(250,4)); lab=(x[:,0]>0).astype(float); lab[::4]=np.nan
    c=Context(x,[False]*4,lab)
    obs=np.isfinite(lab)
    m=RandomForestClassifier(100,min_samples_leaf=5,random_state=0,n_jobs=1).fit(x[obs],lab[obs])
    np.testing.assert_array_equal(m.predict_proba(x),c.label_model.predict_proba(x))
    loss=row_loss(c,x,lab)
    assert np.array_equal(np.isnan(loss),~obs)
    np.testing.assert_allclose(loss[obs],1-m.predict_proba(x[obs])[np.arange(obs.sum()),lab[obs].astype(int)])
    real=0
    for key in (root/'notes/registered_tables.txt').read_text().split():
        with np.load(root/'data/periods'/(key+'.npz')) as data:
            if 'y' not in data.files:continue
            a,b,d=np.split(data['y'],np.cumsum(data['lengths'])[:2])
            if np.isfinite(b).all() and np.isfinite(d).all():continue
        _,_,f,*_=P.contrast(key,1,2)
        q=harm.later_label(key)
        assert np.array_equal(~np.isfinite(b),np.isnan(f))
        assert np.array_equal(~np.isfinite(d),np.isnan(q))
        real+=1
    print('OK: class targets, masked fitting, losses and window eligibility. Real P2/P3 tables with missing labels:',real)


def isolation_test(root):
    keys=(root/'notes/registered_tables.txt').read_text().split()
    for key in keys:
        with np.load(root/'data/periods'/(key+'.npz')) as data:
            z={k:data[k] for k in data.files}
        original=z
        for policy in (plan,frozen_run.plan):
            z={k:v.copy() for k,v in original.items()}
            idx=policy(z['seg'],z['lengths'])
            start=int(z["lengths"][0]) if policy is frozen_run.plan else idx['test'].min()
            if policy is frozen_run.plan:
                assert idx['select'].max()<start<=idx['test'].min()
            # Change labels and features from the first test record onward.
            x,cat,cols,y=encode(z,idx['fit'].ravel())
            # Held-out values must not affect the fitted representation.
            for col in (['x'+str(i) for i in range(len(z['cols']))]+(['y'] if 'y'in z else [])):
                z[col][start:]=np.nan
            a,b,c,d=encode(z,idx['fit'].ravel())
            assert c==cols and np.array_equal(cat,b)
            assert np.array_equal(a[:start],x[:start],equal_nan=True)
            assert np.array_equal(y[:start],d[:start],equal_nan=True)
            assert all(not np.intersect1d(idx[left],idx[right]).size for left,right in [('fit','cal'),('cal','select'),('select','test'),('test','later')])
            assert np.isfinite(x[start:]).any()
    print('OK: holdout corruption left all pre-test features, categories, column sets and targets unchanged on',len(keys),'tables and both time splits.')


def cache_test():
    key='gfz_kp_daily'
    with tempfile.TemporaryDirectory() as td:
        tmp=Path(td)
        sys.path.insert(0,td)
        old=sys.modules.get('strict_sample_method')
        try:
            with patch.object(P,'ROOT',td):
                # Redirect output only.
                src=tmp/'strict_sample_method.py'
                fmt='def same(R, C, ctx):\n    return float({})\n'
                src.write_text(fmt.format(1),encoding='utf8')
                spec='strict_sample_method:same'
                job=('detector',spec,key,'forward')
                orig=P.score
                def quick(key,contrast,custom,**kw):
                    return {'100|drift':np.array([[custom['same'](None,None,None)]])},{},['x'],0.
                def path():
                    return tmp/bench.folder('detector',spec,key)/(key+'.forward.npz')
                with patch.object(P,'score',quick):
                    assert bench.work(job)[2]=='done'
                    first=path()
                    with np.load(first) as q:assert q['100|drift'][0,0]==1.
                    assert bench.work(job)[2]=='cached'
                    saved=src.stat().st_mtime_ns
                    src.write_text(fmt.format(2),encoding='utf8')
                    os.utime(src,ns=(saved,saved))
                    assert bench.work(job)[2]=='done'
                    second=path()
                    assert first!=second
                    with np.load(second) as q:assert q['100|drift'][0,0]==2.
                    assert bench.work(job)[2]=='cached'
                    assert bench.work((*job,'',True))[2]=='done'
                    assert bench.work((*job,'alternate',False))[2]=='done'
                    second.write_bytes(b'partial')
                    assert bench.work(job)[2]=='done'
                    assert bench.work(job)[2]=='cached'
                    # Data, method, tag, and kind must alter the cache.
                    data=tmp/'sample.npz'
                    data.write_bytes(b'one')
                    sig=bench_cache.signature('detector',spec,data)
                    data.write_bytes(b'two')
                    assert sig!=bench_cache.signature('detector',spec,data)
                    assert bench.folder('repair',spec,key)!=bench.folder('detector',spec,key)
                assert P.score is orig
        finally:
            sys.path.remove(td)
            if old is None:sys.modules.pop('strict_sample_method',None)
            else:sys.modules['strict_sample_method']=old
    print('OK: cold hit, warm reuse, same-name same-size same-mtime edit, new score, forced refresh, config tag, corruption, data and method kind.')


if __name__=='__main__':
    cache_test()
    label_test(ROOT)
    isolation_test(ROOT)
