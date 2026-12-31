"""Write the paper tables from the output of paired.py.

    python make_tables.py <benchmark folder>
"""
from pathlib import Path
import sys
import pandas as pd
root=Path(__file__).resolve().parent
source=Path(sys.argv[1])
tex=root.parent/'tex'
stats=pd.read_csv(root/'estimates.csv',index_col=['split','contrast'])
def num(x,d=3,signed=False):
    if 0 < abs(x) < .5*10**(-d): d+=1
    s=f'{x:.{d}f}'
    if s.startswith('0.'): s=s[1:]
    if s.startswith('-0.'): s='-'+s[2:]
    if signed and x>0: s='+'+s
    return s
def ci(metric,split,d=3):
    if metric.startswith('ens_'):
        import json
        v=json.loads((source/'tables'/(split+'_stats.json')).read_text())['summary'][metric[-2:]+'_gain']
        x,a,b=v['mean'],v['lo'],v['hi']
    else:
        x,a,b=stats.loc[(split,metric)].values
    return '$'+num(x,d)+r'$ $['+num(a,d)+', '+num(b,d)+']$'
def table(name,groups):
    lines=[r'\begin{tabular}{@{}lcc@{}}',r'\toprule',r'& Chronological & Whole periods \\']
    for title,rows in groups:
        lines.extend([r'\midrule',r'\multicolumn{3}{@{}l}{\emph{'+title+r'}} \\'])
        for label,col,d in rows:
            if col=='within12':
                lines.append(label+r' & \withinRecent{} & \withinEarly{} \\')
            else:
                lines.append(label+' & '+' & '.join(ci(col,t,d) for t in ['strict','frozen'])+r' \\')
    lines.extend([r'\bottomrule',r'\end{tabular}'])
    (tex/name).write_text('\n'.join(lines)+'\n',encoding='utf8')
table('rank_pairs.tex',[
('Same source of change, different grouping rules',[
('Dated','CD_RD',2),('Injected','CI_RI',2)]),
('Same grouping rule, different sources of change',[
('Consecutive','CD_CI',2),('Random','RD_RI',2)]),
('Difference between the two panel means',[
('First minus second','same_source_minus_windows',2)]),
('Different grouping rules and sources of change',[
('Consec. dated vs.\\ random injected','CD_RI',2),
('Random dated vs.\\ consec. injected','CI_RD',2)]),
('Change in agreement with the consecutive dated ranking',[
('Keep injections','CI_minus_RI',3),
('Keep random grouping','RD_minus_RI',3)])])
table('effects.tex',[
('Rank agreement on injections before reweighting',[
('Correlation of mean ranks','eligible12_CI_RI',2),('Mean within-table correlation','within12',2)]),
('Individual gains on injections, averaged over 12 detectors',[
('Consecutive','raw_CI',3),('Random','raw_RI',3),('Paired difference','raw_gap_I',3)]),
('Ensemble gains after reweighting',[
('Consecutive, injected','ens_CI',3),('Random, injected','ens_RI',3),
('Consecutive, dated','ens_CD',3),('Random, dated','ens_RD',3)]),
('Ensemble gains, consecutive minus random',[
('Injected','matched_gap_I',3),('Dated','matched_gap_D',3)])])
table('cal_checks.tex',[
('Injected changes',[
('Consecutive calibration','cal_c_gap_I',3),('Random calibration','cal_r_gap_I',3),('Individual detectors','raw_gap_I',3)]),
('Dated changes',[
('Consecutive calibration','cal_c_gap_D',3),('Random calibration','cal_r_gap_D',3),('Individual detectors','raw_gap_D',3)])])
table('model_checks.tex',[
('Spearman correlation with AUROC contrasts across tables',[
('Bound, consecutive dated gain','theory_bound_CD',2),
('Ratio, dated gain difference','theory_ratio_D',2),
('Ratio, injected gain difference','theory_ratio_I',2)])])
f=pd.read_csv(source/'tables/frozen_tables.csv',index_col='table').loc['japan_npa_traffic_accidents']
j=[r'\begin{tabular}{@{}llrrr@{}}',r'\toprule',r'Change & Windows & Original & Reweighted & Difference \\',r'\midrule']
for t in ('I','D'):
    if t=='D': j.append(r'\addlinespace[2pt]')
    for m in ('C','R'):
        row=[('Injected' if t=='I' else 'Dated') if m=='C' else '',('Consecutive' if m=='C' else 'Random')]
        for k in ('plain','weighted','gain'):
            row.append('$'+num(f[m+t+'_'+k],3,k=='gain')+'$')
        j.append(' & '.join(row)+r' \\')
j.extend([r'\bottomrule',r'\end{tabular}'])
(tex/'example_case.tex').write_text('\n'.join(j)+'\n',encoding='utf8')
cmd=[]
for k,sp,label in [('rankEditRecent','strict','CI_RI'),('rankEditEarly','frozen','CI_RI')]:
    cmd.append('\\newcommand{\\'+k+'}{'+num(stats.loc[(sp,label),'estimate'],2)+'}')
for k,sp,label in [('largerInj','now','large'),('shiftInj','now','difference'),('twelveRecent','strict','eligible12_CI_RI'),('twelveEarly','frozen','eligible12_CI_RI')]:
    cmd.append('\\newcommand{\\'+k+'}{'+ci(label,sp,2 if k.startswith('twelve') else 3)+'}')
by_detector=pd.read_csv(root/'by_detector.csv')
for split,letter in [('strict','Recent'),('frozen','Early')]:
    s=by_detector[by_detector.split==split]
    assert len(s)==12
    for name,val in [('greater',str(int((s.CI>s.RI).sum()))),('rhoTwelve',num(stats.loc[(split,'eligible12_CI_RI'),'estimate'],2)),('rawDifference',num(stats.loc[(split,'raw_gap_I'),'estimate'],3))]:
        cmd.append('\\newcommand{\\'+name+letter+'}{'+val+'}')
(tex/'pair_values.tex').write_text('\n'.join(cmd)+'\n',encoding='utf8')

# Gains of individual detectors; differences are taken before rounding.
labels={'KS_min':'KS, minimum $p$','KS_Fisher':'KS, Fisher','PSI':'PSI','JS_max':'Jensen--Shannon',
        'Wasserstein':'Wasserstein','MeanShift':'Mean shift','CorrShift':'Correlation shift',
        'MMD':'MMD','Energy':'Energy','kNN':'Nearest neighbours','PCA_rec':'PCA error','C2ST_LR':'C2ST, logistic'}
lines=[r'\begin{tabular}{@{}lrrrrrr@{}}',r'\toprule',
       r' & \multicolumn{3}{c}{Chronological} & \multicolumn{3}{c}{Whole periods} \\',
       r'\cmidrule(lr){2-4}\cmidrule(l){5-7}',
       r'Detector & $\Delta_{\mathrm c}$ & $\Delta_{\mathrm r}$ & Diff. & $\Delta_{\mathrm c}$ & $\Delta_{\mathrm r}$ & Diff. \\',r'\midrule']
for det,name in labels.items():
    row=[name]
    for sp in ('strict','frozen'):
        v=by_detector[(by_detector.detector==det)&(by_detector.split==sp)]
        assert len(v)==1
        c,r=v.iloc[0][['CI','RI']]
        row.extend('$'+num(x,3)+'$' for x in (c,r,c-r))
    lines.append(' & '.join(row)+r' \\')
lines.extend([r'\bottomrule',r'\end{tabular}'])
(tex/'method_gains.tex').write_text('\n'.join(lines)+'\n',encoding='utf8')


# Join the summaries of the two splits.
def original_rows(filename,n):
    import re
    result={}
    for line in (tex/filename).read_text(encoding='utf8').splitlines():
        if not line.endswith(r'\\'): continue
        fields=[x.strip() for x in line[:-2].split('&')]
        if len(fields)==n+1 and re.fullmatch(r'[.]\d{3}',fields[1]):
            assert fields[0] not in result
            result[fields[0]]=fields[1:]
    return result
first=original_rows('tab_detectors.tex',7)
second=original_rows('tab_detector_repairs.tex',5)
assert len(first)==24 and len(second)==25 and set(second)-set(first)=={'Ensemble of 12'}
for key,v in first.items():
    assert [v[0],v[-1]]==[second[key][0],second[key][3]]
lines=[r'\begin{tabular}{@{}lccccccccccc@{}}',r'\toprule',
       r' & \multicolumn{7}{c}{Consecutive windows, forward split} & \multicolumn{2}{c}{Alarms (\%)} & \multicolumn{2}{c}{Random, injected} \\',
       r'\cmidrule(lr){2-8}\cmidrule(lr){9-10}\cmidrule(l){11-12}',
       r'Detector & Base & Late & Large & High loss & Divide & Drop & Shuffled & Ref. & Target & Base & Divide \\']
for j,key in enumerate(second):
    v=second[key]
    if j in [0,16,18]:lines.append(r'\midrule')
    r=first.get(key,[v[0]]+['--']*5+[v[3]])
    adjusted=v[1:3]+['--'] if j<18 else ['--','--',v[1]]
    cols=[key]+r[:4]+adjusted+r[4:6]+[r[6],v[4] or '--']
    assert len(cols)==12
    lines.append(' & '.join(cols)+r' \\')
lines.extend([r'\bottomrule',r'\end{tabular}'])
(tex/'overview.tex').write_text('\n'.join(lines)+'\n',encoding='utf8')
