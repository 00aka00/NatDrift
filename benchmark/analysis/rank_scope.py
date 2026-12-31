"""Compare the correlation of mean ranks with the mean within-table correlation.

    python rank_scope.py <benchmark folder>

Run after paired.py and before make_tables.py.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

root=Path(sys.argv[1])
store=Path(__file__).resolve().parent
tables=(root/'notes/registered_tables.txt').read_text().split()
assert len(tables)==len(set(tables))==67
resamples=np.random.default_rng(0).integers(0,67,(10000,67))
stats=pd.read_csv(store/'estimates.csv',index_col=['split','contrast'])
macro=[]
data=[]
for sp,when in [('strict','Recent'),('frozen','Early')]:
    scores=pd.read_csv(root/'tables'/(sp+'_auroc.csv'),float_precision='round_trip',index_col=['table','condition'])
    eligible=[name[9:] for name in scores.columns if name.startswith('weighted_')]
    assert scores.index.is_unique and len(eligible)==12
    def get(code):
        return scores.xs(code,level='condition').loc[tables,eligible].to_numpy()
    c,r=get('CI'),get('RI')
    assert np.isfinite(c).all() and np.isfinite(r).all()
    # Half-integer rank sums preserve exact ties between methods.
    # Every table has all twelve methods, so normalising ranks is unnecessary.
    rc,rr=rankdata(c,axis=1),rankdata(r,axis=1)
    across=spearmanr(rc.sum(0),rr.sum(0)).statistic
    assert abs(across-stats.loc[(sp,'eligible12_CI_RI'),'estimate'])<1e-12
    within=np.array([spearmanr(a,b).statistic for a,b in zip(c,r)])
    assert np.isfinite(within).all()
    lo,hi=np.quantile(within[resamples].mean(axis=1),[.025,.975])
    print(sp,'mean ranks',across,'within-table mean',within.mean(),'CI',lo,hi)
    data.extend((sp,t,v) for t,v in zip(tables,within))
    fmt=lambda x:f'{x:.2f}'.lstrip('0')
    macro.append('\\newcommand{\\within'+when+'}{$'+fmt(within.mean())+r'\, ['+fmt(lo)+', '+fmt(hi)+']$}')
pd.DataFrame(data,columns=['split','table','rho_12_CI_RI']).to_csv(store/'injection_within.csv',index=False)
(store.parent/'tex'/'rank_scope.tex').write_text('\n'.join(macro)+'\n',encoding='utf-8')
