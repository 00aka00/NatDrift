"""Faster bin-edge search for the gradient boosting of scikit-learn 1.9.1, with identical results.

    python strict_batch.py --jobs 8
"""
from strict_run import *
from sklearn.ensemble._hist_gradient_boosting import binning

def vector(x,w,q,raw):
    # Input: sorted finite values with strictly
    # positive weights. Ties and midpoints as in scikit-learn.
    if (x.ndim!=1 or w.ndim!=1 or x.dtype!=np.float64 or
            not np.isfinite(x).all() or not (w>0).all()):
        return raw(x,w,q,average=True)
    order=np.argsort(x[:,None],axis=0,stable=False).ravel()
    x=x[order]
    cdf=np.cumsum(w[order].astype(x.dtype))
    point=q/100*cdf[-1]
    idx=np.minimum(np.searchsorted(cdf,point),len(x)-1)
    return np.where(cdf[idx]-point>np.finfo(x.dtype).eps,x[idx],
                    (x[idx]+x[np.minimum(idx+1,len(x)-1)])/2)


def install():
    if getattr(binning._weighted_percentile,'batched',False) or sklearn.__version__!='1.9.1':
        return
    raw=binning._weighted_percentile
    q=np.linspace(0,100,num=256)[1:-1]
    keys={value:i for i,value in enumerate(q)}
    state=[None,None,None]
    def many(x,w,p=50,average=False,**kw):
        if not average or kw or not np.isscalar(p) or p not in keys:
            return raw(x,w,p,average=average,**kw)
        if state[0] is not x or state[1] is not w:
            state[:]=[x,w,vector(x,w,q,raw)]
        return state[2][keys[p]]
    many.batched=True
    binning._weighted_percentile=many

def verify(root):
    raw=binning._weighted_percentile
    q=np.linspace(0,100,num=256)[1:-1]
    for n in (1066,1067,1600):
        rand=np.random.default_rng(n)
        w=rand.choice([.5,8.0],n)
        for x in [np.sort(rand.normal(size=n)),np.sort(rand.integers(0,390,n)).astype(float)]:
            v=vector(x,w,q,raw)
            assert np.array_equal(v,[raw(x,w,p,average=True) for p in q])
    for n in (1536,1067):
        for j in range(2):
            w=rand.uniform(.1,3,n)
            x=np.sort(np.round(rand.normal(size=n),j+2))
            assert np.array_equal(vector(x,w,q,raw),raw(x,w,q,average=True))
    print('Scalar and batched weighted percentiles agree exactly.',flush=True)
    data=root/'data/periods'
    cases=[]
    for key in ('beutenberg_weather_jena','japan_npa_traffic_accidents','cincinnati_fleet'):
        with np.load(data/(key+'.npz')) as z:
            b=plan(z['seg'],z['lengths'])
            x,y,c,score,cols=build(z,b['fit'],True)
        f=_boost()
        for v in ('test','later'):
            t=x[b[v][0]]
            cases.append((c.pool,t,c,f(c.pool,t,c)))
    install()
    f=_boost()
    for R,C,ctx,original in cases:
        assert f(R,C,ctx)==original
    print('All six classifier scores are identical.',flush=True)

def _boost():
    from repairs import _unequal
    return _unequal()['C2ST_GBDT']

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--root',type=Path,default=ROOT)
    cli.add_argument('--out',type=Path)
    cli.add_argument('--jobs',type=int,default=6)
    cli.add_argument('--test',action='store_true')
    cli.add_argument('--tables',default='all')
    cli.add_argument('--reverse',action='store_true')
    a=cli.parse_args()
    if a.test:verify(a.root);raise SystemExit()
    keys=(a.root/'notes/registered_tables.txt').read_text().split() if a.tables=='all' else a.tables.split(',')
    if a.reverse:keys.reverse()
    out=a.out or a.root/'results_strict'
    out.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(max_workers=a.jobs,initializer=install) as pool:
        futures=[pool.submit(task,(a.root,out,k,True)) for k in keys]
        for i,job in enumerate(as_completed(futures)):print(i+1,job.result(),time.ctime(),flush=True)
