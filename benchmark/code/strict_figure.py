"""Figure: later performance after changing the calibration or the detector selection."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from figures_periods import BLUE, ORANGE, INK, GRID, SUB, plt
from matplotlib.ticker import FixedLocator

def plot(csv,target,preview=False):
    s=pd.read_csv(csv,index_col='table')
    if not preview:assert len(s)==67
    fig,axes=plt.subplots(1,2,figsize=(3.32,1.86))
    fig.subplots_adjust(wspace=.25,left=.122,right=.985,top=.85,bottom=.19)
    pairs=[('m23_RV','m23_CV','Selected detector AUROC'),('alarm_plain_r_test','alarm_plain_c_test','Reference alarm rate')]
    for i,(ax,(x,y,title)) in enumerate(zip(axes,pairs)):
        m=s.groupby([x,y]).size().reset_index(name='count').sort_values('count',ascending=False)
        ax.set_aspect('equal')
        ax.set_xlim(-.08,1.08);ax.set_ylim(-.08,1.08)
        ax.set_title(title,fontsize=7.75,pad=3.7)
        for u in [.25,.5,.75,1]:
            ax.axhline(u,lw=.5,color=GRID,zorder=0)
            ax.axvline(u,lw=.5,color=GRID,zorder=0)
        ax.plot([0,1],[0,1],color='#848484',lw=.8,zorder=1,ls=(0,(2,2)))
        ax.set_xticks([0,.5,1],['0','.5','1'])
        ax.set_yticks([0,.5,1],['0','.5','1'])
        color=np.where(abs(m[y]-m[x])<1e-12,'#636363',np.where(m[y]>m[x],BLUE,ORANGE))
        ax.scatter(m[x],m[y],s=11*m['count'],facecolor=color,linewidth=.35,edgecolor='white',alpha=.82,zorder=2)
        ax.set_xlabel('Random windows',labelpad=1.6,fontsize=7.5)
        if i==0:ax.set_ylabel('Consecutive windows',labelpad=1.1,fontsize=7.5)
    target.parent.mkdir(exist_ok=True,parents=True)
    fig.savefig(target,metadata={'CreationDate':None,'ModDate':None},pad_inches=.045)
    plt.close(fig)
if __name__=='__main__':
    root=Path(__file__).resolve().parents[1]
    cli=argparse.ArgumentParser()
    cli.add_argument('--input',type=Path,default=root/'tables/strict_tables.csv')
    cli.add_argument('--output',type=Path,default=root/'tex/fig/decisions.pdf')
    cli.add_argument('--preview',action='store_true')
    a=cli.parse_args()
    if a.preview and a.output.resolve()==(root/'tex/fig/decisions.pdf').resolve():raise ValueError('Set a separate draft output path')
    plot(a.input,a.output,a.preview)
