"""Recall of high-loss windows when a fixed share of windows is reviewed.

    python strict_budget.py [--frozen]
"""
from strict_run import Path,ROOT,np,json,argparse,ALL,WEIGHTED
from strict_report import ensemble,DIV,level,summarize,pd

def topk(y,s,k):
    # Uniform tie-breaking in expectation. Exactly k positions, independent of labels.
    assert np.isfinite(s).all() and k>=1
    cutoff=np.sort(s)[-k]
    tie=s==cutoff
    above=s>cutoff
    weights=above+(k-above.sum())/tie.sum()*tie
    assert abs(weights.sum()-k)<1.e-10
    hits=float(weights[y].sum())
    return hits/y.sum(),hits/k

def evaluate(z):
    target=[]
    for phase in ('cal','test','later'):
        n=z['nlabel_'+phase]
        s=z['loss_sum_'+phase]
        valid=(n>=50)&np.isfinite(s)
        target.append((s[valid]/n[valid],z[phase+'_c'][valid]))
    if len(target[0][0])<10 or not all(len(y) for y,x in target[1:]):return None
    loss=np.concatenate([y for y,x in target[1:]])
    high=loss>level(target[0][0])
    if min(high.sum(),(~high).sum())<5:return None
    windows=np.vstack([x for y,x in target[1:]])
    k=max(1,int(np.floor(.05*len(high)+.5)))
    v=dict(windows=len(high),reviews=k,high=int(high.sum()))
    scores=dict(consecutive=ensemble(windows,z['cal_c'],WEIGHTED),
                random=ensemble(windows,z['cal_r'],WEIGHTED),
                weighted=ensemble(windows,z['cal_c'],DIV),
                chart=windows[:,ALL.index('T2_summary')],forest=windows[:,ALL.index('C2ST_RF')])
    for name,s in scores.items():
        v[name+'_recall'],v[name+'_precision']=topk(high,s,k)
    for metric in ['precision','recall']:
        v['calibration_'+metric]=v['consecutive_'+metric]-v['random_'+metric]
        v['weighting_'+metric]=v['weighted_'+metric]-v['consecutive_'+metric]
    return v

def report(root,folder,dest,prefix):
    stats=pd.read_csv(dest/(prefix+'_tables.csv'),index_col='table')
    assert len(stats)==67
    rows={}
    for k in stats.index:
        with np.load(folder/(k+'.npz'),allow_pickle=False) as z:
            v=evaluate(z)
        if v:rows[k]=v
    tab=pd.DataFrame(rows).T
    assert set(tab.index)==set(stats.index[stats.loss50_family.notna()])
    np.testing.assert_equal(tab.high.to_numpy(),stats.loc[tab.index,'loss50_bad'].to_numpy())
    tab.to_csv(dest/(prefix+'_budget.csv'),index_label='table')
    summary={k:summarize(tab[k]) for k in tab}
    summary['totals']={k:int(tab[k].sum()) for k in ['windows','high','reviews']}
    (dest/(prefix+'_budget.json')).write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf8')
    print(len(tab),'tables',summary['totals'])
    for k in summary:
        if k.endswith('recall'):print(k,*[round(summary[k][j],5) for j in ('mean','lo','hi')])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--frozen',action='store_true')
    p.add_argument('--results',type=Path)
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    prefix='frozen' if a.frozen else 'strict'
    report(a.root,a.results or a.root/('results_'+prefix),a.out or a.root/'tables',prefix)
