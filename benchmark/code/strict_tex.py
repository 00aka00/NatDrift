"""Write the LaTeX values and tables of the equal-history splits."""
from pathlib import Path
import argparse,json

def num(n,d=3):
    t=f'{abs(n):.{d}f}'
    if t.startswith('0.'):t=t[1:]
    return ('-' if n<0 and float(t)!=0 else '')+t

def point(s,d=3,key='mean'):
    return '$'+num(s[key],d)+'$'

def ci(s,d=3,key='mean'):
    return '$'+num(s[key],d)+r'\, ['+num(s['lo'],d)+', '+num(s['hi'],d)+']$'

def build(path,out,preview=False):
    allsets=[]
    files=[]
    for name in ['strict','frozen']:
        path1=path/(name+'_stats.json')
        if preview and not path1.exists():path1=path/'strict_stats.json'
        data=json.loads(path1.read_text(encoding='utf8'))
        s=data['summary'];r=data['ranks'];c=s['counts']
        if not preview:assert c['n']==67
        files.append((s,r))
        prefix='chro' if name=='strict' else 'whole'
        def command(k,v):allsets.append(r'\newcommand{\%s%s}{%s}'%(prefix,k,v))
        for key,label in [('CD_plain','Base'),('CD_weighted','New'),('CD_gain','Gain'),
            ('CI_gain','EditGain'),('RD_gain','RandGain'),('RI_gain','RandEditGain'),
            ('period_gap','DateGap'),('edit_gap','EditGap'),('CD_family','Family'),('CD_order','Order'),
            ('clock_CD_gain','ClockGain'),('noclock_CD_gain','OtherGain'),('fine_CD_gain','FineGain'),
            ('CD_without_bbsd','NoLabel'),('m23_RV','R'),('m23_CV','C'),('m23_injected_diff','Select'),
            ('m23_means_diff','Fixed'),('m16_injected_diff','Small'),('loss50_family','LossFamily'),
            ('loss50_chart_ens','LossChart'),('loss50_adjustment','LossGain')]:
            command(label,point(s[key]))
            command(label+'CI',ci(s[key],4 if key=='CD_family' else 3))
        if not name=='frozen':
            command('PastCI',ci(s['m23_past_diff']))
            command('PastRank',point(r['23_past'],2,'rho'))
            command('PastRankCI',ci(r['23_past'],2,'rho'))
        for key,label in [('23_RI','RandRank'),('23_CI','BlockRank'),('23_RD','DateRank'),
                           ('23_RV','PreRandRank'),('23_CV','PreBlockRank'),('16_RI','CommonRank')]:
            command(label,point(r[key],2,'rho'))
            command(label+'CI',ci(r[key],2,'rho'))
        for key,label in [('alarm_plain_r_test','RandAlarm'),('alarm_plain_c_test','BlockAlarm'),
                          ('alarm_plain_r_later','RandLater'),('alarm_plain_c_later','BlockLater')]:
            command(label,f"{100*s[key]['mean']:.1f}"+r'\%')
        v=s['reference_alarm_gap']
        command('AlarmGap',f"{100*v['mean']:.1f} [{100*v['lo']:.1f}, {100*v['hi']:.1f}]")
        for key,label in [('changed_23','Changed'),('all_signs','AllSigns'),('both_positive','Both'),
                          ('clock','Clock'),('has_model','Labels')]:
            command(label,c[key])
        for key,label in [('positive','Won'),('negative','Lost'),('zero','Tied')]:
            command(label,s['m23_injected_diff'][key])
        for key,label in [('loss50_ens12_recall','Recall'),('loss50_ens12_fpr','Fpr'),('loss50_cal_r_recall','RandRecall'),
                          ('loss50_cal_r_fpr','RandFpr'),('loss50_weighted12_recall','WeightRecall'),('loss50_weighted12_fpr','WeightFpr')]:
            command(label, f"{s[key]['mean']*100:.1f}"+r'\%')
        command('LossN',s['loss50_family']['n'])
        if not preview:
            budget=json.loads((path/(name+'_budget.json')).read_text(encoding='utf8'))
            command('Capacity',ci(budget['calibration_recall']))
            command('WeightCapacity',ci(budget['weighting_recall']))
            command('Coverage',ci(s['loss50_family']))
            command('BudgetN',budget['totals']['reviews'])
            command('BudgetRand',f"{100*budget['random_recall']['mean']:.1f}"+r'\%')
            command('BudgetBlock',f"{100*budget['consecutive_recall']['mean']:.1f}"+r'\%')
        command('Top',r['23_CD']['top_history'])
        command('TopR',r['23_RI']['top_history'])
    if not preview:
        a=json.loads((path/'strict_events.json').read_text(encoding='utf8'))['all']
        for key,label in [('plain_c_reference','EventRef'),('plain_c_event','EventHit'),('plain_r_reference','EventRandomRef'),('plain_r_event','EventRandomHit')]:
            assert a[key]['n']==15
            allsets.append(r'\newcommand{\audit%s}{%.1f\%%}'%(label,a[key]['mean']*100))
    out.mkdir(exist_ok=True)
    title=('% Layout preview only, incomplete input\n' if preview else '% Rebuilt by code/strict_tex.py, 67 tables per split.\n')
    (out/'strict_values.tex').write_text(title+'\n'.join(allsets)+'\n',encoding='utf8')
    def table(rows,filename):
        lines=[r'\begin{tabular}{@{}lcc@{}}',r'\toprule',r'& Chronological & Whole periods \\',r'\midrule']
        for item in rows:
            if isinstance(item,str):
                lines.append(r'\multicolumn{3}{@{}l}{\emph{'+item+r'}} \\')
                continue
            tag,key=item
            if tag is None:lines.append(r'\midrule');continue
            vals=[]
            for s,r in files:
                if key.startswith('23_'):v=ci(r[key],2,'rho')
                elif key=='coverage':v=str(s['loss50_family']['n'])+' / '+str(s['loss90_family']['n'])
                else:v=ci(s[key],4 if key=="CD_family" else 3)
                vals.append(v)
            lines.append(tag+' & '+' & '.join(vals)+r' \\')
        lines.extend([r'\bottomrule',r'\end{tabular}'])
        (out/filename).write_text(title+'\n'.join(lines)+'\n',encoding='utf8')
    table(['Rank correlation with consecutive, dated windows',
        ('Consec., edited','23_CI'),('Random, dated','23_RD'),('Random, edited','23_RI'),(None,None),
        'Change in AUROC after reweighting the ensemble',
        ('Consec., dated','CD_gain'),('Random, dated','RD_gain'),('Consec., edited','CI_gain'),
        ('Random, edited','RI_gain'),(None,None),'Reweighting gain on consecutive minus random windows',
        ('Dated','period_gap'),('Edited','edit_gap')],'strict_main.tex')
    table(['Consecutive test windows from different periods',
        ('History $-$ two-sample','CD_family'),('Ordered $-$ shuffled','CD_order'),
        ('Omit BBSD$^{a}$','CD_without_bbsd'),('Reweight, fine$^{b}$','fine_CD_gain'),
        (None,None),'Selection by consecutive vs. random injections',
        ('All methods','m23_injected_diff'),('Two-sample only','m16_injected_diff'),
        (None,None),'High loss on consecutive windows',
        ('Tables (50/90\\%)','coverage'),('Family gap, 50\\%','loss50_family'),
        ('Family gap, 90\\%','loss90_family'),('Reweight, 50\\%','loss50_adjustment'),
        ('Chart vs. 16$^{c}$','loss50_chart_ens')],'strict_detail.tex')

if __name__=='__main__':
    root=Path(__file__).resolve().parents[1]
    p=argparse.ArgumentParser()
    p.add_argument('--tables',type=Path,default=root/'tables')
    p.add_argument('--out',type=Path,default=root/'tex')
    p.add_argument('--preview',action='store_true')
    a=p.parse_args()
    if a.preview and a.out.resolve()==(root/'tex').resolve():raise ValueError('Use a separate directory for incomplete data')
    build(a.tables,a.out,a.preview)
