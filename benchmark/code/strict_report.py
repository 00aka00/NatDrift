"""Tables and intervals for the equal-history splits.

    python strict_report.py [--frozen] [--out DIR]
"""
from strict_run import ROOT,ALL,METHODS,WEIGHTED,HISTORY,DETECTORS,EDIT,plan,windows,fingerprint
from pathlib import Path
import frozen_run
import argparse, json
import numpy as np
import pandas as pd
from scipy.stats import rankdata, ttest_1samp, spearmanr

BASE=list(DETECTORS)
HIST=list(HISTORY)
DIV=['weighted_'+k for k in WEIGHTED]
SHUF=['shuffled_'+k for k in HIST]
BOOT=10000


def auc(a,b):
    """Direct pair comparisons. The positive class is b."""
    a,b=map(np.asarray,(a,b))
    u=a[None,...]
    v=b[:,None,...]
    ok=np.isfinite(a).all(0) & np.isfinite(b).all(0)
    return np.where(ok,((v>u)+.5*(v==u)).mean((0,1)),np.nan)


def level(a):
    n=len(a)
    return np.sort(a,axis=0)[min(n,int(np.ceil((n+1)*.95)))-1]


def ensemble(raw,cal,cols):
    j=[ALL.index(c) for c in cols]
    baseline=cal[:,j]
    j=np.asarray(j)[np.isfinite(baseline).all(axis=0)]
    baseline=cal[:,j]
    return np.clip((raw[:,j]-baseline.mean(axis=0))/(baseline.std(0)+1.e-9),-5.,5.).mean(axis=1)


def scored(raw,cal):
    return np.column_stack([raw]+[ensemble(raw,cal,v) for v in (WEIGHTED,DIV,BASE)])


def summarize(values):
    a=np.asarray(values,dtype=float)
    a=a[np.isfinite(a)]
    if not len(a):return dict(n=0)
    sample=np.random.default_rng(0).integers(0,len(a),(BOOT,len(a)))
    lo,hi=np.percentile(a[sample].mean(axis=1),[2.5,97.5])
    # Count signs to numerical precision.
    return dict(n=len(a),mean=float(a.mean()),lo=float(lo),hi=float(hi),median=float(np.median(a)),
                positive=int(sum(a>1e-12)),negative=int(sum(a< -1e-12)),zero=int(sum(abs(a)<=1.e-12)),
                p=float(ttest_1samp(a,0).pvalue) if len(a)>1 and np.ptp(a)>1e-15 else None)


def rank_agreement(a,b):
    # Fractional ranks within tables; the bootstrap resamples tables and recomputes both mean rankings.
    def ranks(x):
        ok=np.isfinite(x)
        ff=rankdata(x,axis=1,nan_policy='omit')-1
        return ff/(ok.sum(1,keepdims=True)-1)
    a,b=ranks(a),ranks(b)
    n=len(a)
    counts=np.zeros((BOOT,n),np.int16)
    idx=np.random.default_rng(0).integers(n,size=(BOOT,n))
    np.add.at(counts,(np.arange(BOOT)[:,None],idx),1)
    counts=np.vstack((np.ones((1,n)),counts))
    def rank_boot(x):
        t=(counts @ np.nan_to_num(x))/(counts @ np.isfinite(x))
        r=rankdata(t,axis=1)
        r-=r.mean(1,keepdims=True)
        return r/np.linalg.norm(r,axis=1,keepdims=True)
    v=(rank_boot(a)*rank_boot(b)).sum(axis=1)
    lo,hi=np.nanpercentile(v[1:],[2.5,97.5])
    return dict(rho=float(v[0]),lo=float(lo),hi=float(hi))


def check(z,key,root,frozen=False):
    path=root/'data/periods'/(key+'.npz')
    assert z['version'].item()==(frozen_run.version if frozen else fingerprint)(path),('version mismatch',key)
    assert list(z['names'])==ALL
    with np.load(path) as source:
        st=(frozen_run.plan if frozen else plan)(source['seg'],source['lengths'])
        w=windows(st,'whole-period-'+key if frozen else key)
        for label,v in {**st,**w}.items():np.testing.assert_array_equal(v,z['index_'+label])
        for a in ('cal','select','test','later'):
            ordered=z['index_'+a+'_c']
            scrambled=z['index_'+a+'_r']
            assert np.unique(ordered).size==ordered.size
            assert np.array_equal(np.sort(scrambled.ravel()),ordered.ravel())
            assert np.all(np.diff(ordered,axis=1)==1)
            assert np.all(np.diff(source['seg'][ordered],axis=1)==0)
        for a in ('cal','test','later'):
            good=np.isfinite(source['y'][st[a]]).sum(axis=1) if 'y' in source else np.zeros(len(st[a]))
            assert np.array_equal(good,z['nlabel_'+a])
        for a in ('test','select'):
            assert sorted(z['edits_'+a])==sorted(f'{name}-{s}' for name in EDIT for s in range(3))
        assert len(st['fit'].ravel())==1500
        for a in ('select','test','later','cal'):
            for m in ('c','r'):
                for suffix in (['','_edit'] if a in ('select','test') else ['']):
                    x=z[a+'_'+m+suffix]
                    assert x.shape==(18 if suffix else len(st[a]),len(ALL))
                    assert np.isfinite(np.delete(x,ALL.index('BBSD'),axis=1)).all()
                    assert np.isfinite(x[:,ALL.index('BBSD')]).all()==bool(z['has_model'])
        if not frozen:
            for k in ('past_clean','past_later'):
                assert z[k].shape==(15,len(METHODS))
                assert np.isfinite(np.delete(z[k],METHODS.index('BBSD'),axis=1)).all()
        return {a+'_min':int(v.min()) for a,v in st.items()} | {a+'_max':int(v.max()) for a,v in st.items()}


def one(z,key,frozen=False):
    guides=['CV','RV'] if frozen else ['CV','RV','past']
    names=ALL+['ens12','weighted12','ens16']
    scored_groups={}
    perf={}
    for mode in ('c','r'):
        cal=z['cal_'+mode]
        parts=('cal','select','test','later','select_edit','test_edit')
        for part in parts:
            x=z[part.split('_')[0]+'_'+mode+('_edit' if part.endswith('_edit') else '')]
            scored_groups[mode,part]=scored(x,cal)
        for label,a,b in [('d','test','later'),('i','test','test_edit'),('v','select','select_edit')]:
            perf[(mode+label).upper()]=pd.Series(auc(scored_groups[mode,a],scored_groups[mode,b]),index=names)
    if not frozen:perf['past']=pd.Series(auc(z['past_clean'],z['past_later']),index=METHODS)
    perf=pd.DataFrame(perf).T.reindex(columns=names)
    primary=perf.loc['CD']
    v={'table':key,'clock':bool(z['clock'].any()),'p':len(z['cols']),'train_labels':int(z['observed_fit']),
       'has_model':bool(z['has_model']),'allowed':int(primary[METHODS].notna().sum())}
    for k in ('CD','CI','RD','RI','CV','RV'):
        p=perf.loc[k]
        v[k+'_plain']=p.ens12
        v[k+'_weighted']=p.weighted12
        v[k+'_gain']=p.weighted12-p.ens12
        v[k+'_history']=p[HIST].mean()
        v[k+'_two']=p[BASE].mean()
        v[k+'_family']=v[k+'_history']-v[k+'_two']
        v[k+'_order']=(p[HIST].to_numpy()-p[SHUF].to_numpy()).mean()
    v['period_gap']=v['CD_gain']-v['RD_gain']
    v['edit_gap']=v['CI_gain']-v['RI_gain']
    v['interaction']=v['period_gap']-v['edit_gap']
    v['chart_minus_rf']=primary.T2_summary-primary.C2ST_RF
    v['means_minus_rf']=primary.T2_blocks-primary.C2ST_RF
    # Restrict candidates to detectors available for all pre-test comparisons.
    for m in (16,23):
        candidates=METHODS[:m]
        avail=perf.loc[guides,candidates].notna().all(axis=0)
        pool=[c for c in candidates if avail[c]]
        assert np.isfinite(primary[pool]).all()
        for g in guides:
            win=perf.loc[g,pool].idxmax()
            v[f'm{m}_{g}_choice']=win
            v[f'm{m}_{g}']=primary[win]
            v[f'm{m}_{g}_minus_RF']=primary[win]-primary.C2ST_RF
            v[f'm{m}_{g}_minus_T2']=primary[win]-primary.T2_blocks
            v[f'm{m}_{g}_ties']=int(sum(perf.loc[g,pool]==perf.loc[g,win]))
        v[f'm{m}_changed']=v[f'm{m}_CV_choice']!=v[f'm{m}_RV_choice']
        v[f'm{m}_injected_diff']=v[f'm{m}_CV']-v[f'm{m}_RV']
        if not frozen:v[f'm{m}_past_diff']=v[f'm{m}_past']-v[f'm{m}_RV']
        v[f'm{m}_means_diff']=primary.T2_blocks-v[f'm{m}_RV']
        v[f'm{m}_rf_diff']=primary.C2ST_RF-v[f'm{m}_RV']
    for m in ('c','r'):
        cal=z['cal_'+m]
        for group,features in [('plain',WEIGHTED),('weighted',DIV)]:
            cutoff=level(ensemble(cal,cal,features))
            for phase in ('test','later'):
                q=ensemble(z[phase+'_c'],cal,features)
                v[f'alarm_{group}_{m}_{phase}']=np.mean(q>cutoff)
    v['reference_alarm_gap']=v['alarm_plain_r_test']-v['alarm_plain_c_test']
    v['later_alarm_gap']=v['alarm_plain_r_later']-v['alarm_plain_c_later']
    v['weighted_alarm_gap']=v['alarm_weighted_c_test']-v['alarm_plain_c_test']
    for threshold in (50,90,100):
        prefix=f'loss{threshold}_'
        per=[]
        for phase in ('cal','test','later'):
            n=z['nlabel_'+phase]
            loss=z['loss_sum_'+phase]/np.maximum(n,1)
            valid=(n>=threshold)&np.isfinite(loss)
            v[prefix+phase+'_count']=int(valid.sum())
            per.append((loss[valid],scored_groups['c',phase][valid]))
        if len(per[0][0])<10 or not len(per[1][0]) or not len(per[2][0]):continue
        cut=level(per[0][0])
        y=np.r_[per[1][0],per[2][0]]
        s=np.vstack([per[1][1],per[2][1]])
        bad=y>cut
        v[prefix+'bad']=bad.sum()
        if min(bad.sum(),(~bad).sum())<5:continue
        d=pd.Series(auc(s[~bad],s[bad]),index=names)
        v[prefix+'family']=d[HIST].mean()-d[BASE].mean()
        v[prefix+'history']=d[HIST].mean()
        v[prefix+'two']=d[BASE].mean()
        v[prefix+'chart_ens']=d.T2_summary-d.ens16
        v[prefix+'adjustment']=d.weighted12-d.ens12
        # Both calibrations are applied to the same test blocks.
        for mode in ('c','r'):
            cal=z['cal_'+mode]
            scores=ensemble(np.vstack([x[:,:len(ALL)] for _,x in per[1:]]),cal,WEIGHTED)
            flagged=scores>level(ensemble(cal,cal,WEIGHTED))
            v[prefix+'cal_'+mode+'_recall']=flagged[bad].mean()
            v[prefix+'cal_'+mode+'_fpr']=flagged[~bad].mean()
            v[prefix+'cal_'+mode+'_rate']=flagged.mean()
        # Recall with cutoffs from the calibration windows.
        for method in ('ens12','weighted12','T2_summary','C2ST_RF'):
            i=names.index(method)
            pred=s[:,i]>level(scored_groups['c','cal'][:,i])
            v[prefix+method+'_recall']=pred[bad].mean()
            v[prefix+method+'_fpr']=pred[~bad].mean()
        assert v[prefix+'cal_c_recall']==v[prefix+'ens12_recall']
        assert v[prefix+'cal_c_fpr']==v[prefix+'ens12_fpr']
        for metric in ('recall','fpr'):
            v[prefix+metric+'_diff']=v[prefix+'weighted12_'+metric]-v[prefix+'ens12_'+metric]
    return v,perf


def analyze(root,folder,dest,allow_partial=False,frozen=False):
    guides=['CV','RV'] if frozen else ['CV','RV','past']
    prefix='frozen' if frozen else 'strict'
    keys=(root/'notes/registered_tables.txt').read_text().split()
    assert len(keys)==len(set(keys))==67
    if allow_partial:
        keys=[k for k in keys if (folder/(k+'.npz')).exists()]
    dest.mkdir(parents=True,exist_ok=True)
    rows=[]; stats={}; boundaries={}
    for k in keys:
        with np.load(folder/(k+'.npz'),allow_pickle=False) as z:
            raw={j:z[j] for j in z.files}
        boundaries[k]=check(raw,k,root,frozen)
        v,d=one(raw,k,frozen)
        rows.append(v);stats[k]=d
    S=pd.DataFrame(rows).set_index('table')
    P=pd.concat(stats,names=['table','condition'])
    P.to_csv(dest/f'{prefix}_auroc.csv')
    S.to_csv(dest/f'{prefix}_tables.csv')
    pd.DataFrame.from_dict(boundaries,orient='index').to_csv(dest/f'{prefix}_indices.csv',index_label='table')
    print(len(S),'tables,',int(S.clock.sum()),'clock,',int(S.has_model.sum()),'label models')
    numeric=[c for c in S.columns if pd.api.types.is_numeric_dtype(S[c])]
    summary={k:summarize(S[k]) for k in numeric}
    coarse=json.loads((root/'tables/checks_periods.json').read_text(encoding='utf8'))['random_within_day']
    for k in ('CD_gain','CI_gain','RD_gain','RI_gain','period_gap','edit_gap','CD_family','CD_order','RI_family','RI_order','m23_injected_diff','m23_past_diff','reference_alarm_gap'):
        if k not in S:continue
        for tag,x in [('clock',S.clock),('noclock',~S.clock),('fine',~S.index.isin(coarse))]:
            summary[tag+'_'+k]=summarize(S.loc[x,k])
    dirs=(S.CD_gain>0)&(S.RD_gain<0)&(S.CI_gain>0)&(S.RI_gain<0)
    both=(S.period_gap>0)&(S.edit_gap>0)
    for g in ('CD','CI','RI','RD'):
        p=P.xs(g,level=1)
        summary[g+'_without_bbsd']=summarize(p[HIST].mean(axis=1)-p[[n for n in BASE if n!='BBSD']].mean(axis=1))
    summary['counts']={'n':len(S),'both_positive':int(both.sum()),'all_signs':int(dirs.sum()),'clock':int(S.clock.sum()),'has_model':int(S.has_model.sum())}
    ranks={}
    for m in (16,23):
        a=METHODS[:m]
        data={g:P.xs(g,level=1).loc[keys,a] for g in ['CD','CI','RD','RI']+guides}
        for g,t in data.items():
            place=t.rank(axis=1).subtract(1).div(t.notna().sum(axis=1)-1,axis=0).mean().sort_values(ascending=False)
            ranks[f'{m}_{g}']=dict(place=place.index.tolist(),top_history=int(sum(i in HIST for i in place.index[:7])))
            if g!='CD':
                ranks[f'{m}_{g}'].update(rank_agreement(data['CD'].to_numpy(),t.to_numpy()))
                within=[spearmanr(x,y,nan_policy='omit').statistic for x,y in zip(data['CD'].to_numpy(),t.to_numpy())]
                ranks[f'{m}_{g}']['within']=summarize(within)
        for g in guides:
            ranks[f'{m}_{g}']['winners']={k:int(x) for k,x in S[f'm{m}_{g}_choice'].value_counts().items()}
        summary['counts'][f'changed_{m}']=int(S[f'm{m}_changed'].sum())
    for key in ('CD_gain','CD_family','CD_order','m23_injected_diff','reference_alarm_gap'):
        assert summary[key]['n']==len(keys)
    result=dict(summary=summary,ranks=ranks)
    (dest/f'{prefix}_stats.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')
    for k in ('CD_plain','CD_weighted','CD_gain','CI_gain','RD_gain','RI_gain','period_gap','edit_gap','interaction','clock_CD_gain','noclock_CD_gain','CD_family','RI_family','CD_order','RI_order','m23_RV','m23_CV','m23_past','m23_injected_diff','m23_past_diff','m16_injected_diff','m16_past_diff','m23_means_diff','chart_minus_rf','alarm_plain_r_test','alarm_plain_c_test','loss50_family','loss50_adjustment','loss90_family','loss50_chart_ens'):
        z=summary.get(k)
        if z and z['n']:
            print(f"{k:27s} {z['mean']:+.5f} [{z['lo']:+.5f}, {z['hi']:+.5f}] n={z['n']}; signs {z['positive']}/{z['negative']}/{z['zero']}")
    print(summary['counts'])
    for k,r in ranks.items():
        if 'rho' in r:print(k,*(round(r[j],4) for j in ['rho','lo','hi']),'top7',r['top_history'])
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--results',type=Path)
    p.add_argument('--out',type=Path)
    p.add_argument('--frozen',action='store_true',help='Fit, calibrate and select entirely within P1')
    p.add_argument('--partial',action='store_true',help='Development only. Never used for publication.')
    a=p.parse_args()
    if a.partial and a.out is None:raise ValueError('Partial output needs a separate destination')
    analyze(a.root,a.results or a.root/('results_frozen' if a.frozen else 'results_strict'),a.out or a.root/'tables',a.partial,a.frozen)
