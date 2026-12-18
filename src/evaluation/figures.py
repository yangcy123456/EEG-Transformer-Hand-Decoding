"""Regenerate aggregate charts from the distributed statistics or a completed run."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from matplotlib.ticker import MaxNLocator

def draw(aggregate, output):
    output.mkdir(parents=True,exist_ok=True)
    colors=['#194e72','#cf623a','#358477','#6d5494']
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,
                         'font.size':10,'svg.fonttype':'none','axes.titleweight':'bold'})
    def save(fig,name):
        fig.tight_layout(pad=1.6)
        for suffix in ('png','svg'):
            fig.savefig(output/(name+'.'+suffix),dpi=300,bbox_inches='tight')
        plt.close(fig)
    def get(name):
        return pd.read_csv(aggregate/(name+'.csv'))
    def style(ax):
        ax.grid(axis='y',color='#dce3e8',linewidth=.65)
        ax.set_axisbelow(True)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    if (aggregate/'self_loss.csv').exists():
        d=get('self_loss')
        fig,axes=plt.subplots(1,2,figsize=(9,3.65),sharey=True)
        for ax,k,title in zip(axes,['basic','enhanced'],['Band-pass','Robust preprocessing']):
            for color,m in zip(colors,['S1','S5','S6','S7']):
                sub=d.loc[(d.model==m)&(d.prep==k)]
                ax.plot(sub.epoch,sub.train_loss_mean,'o-',color=color,label=m,ms=3)
            ax.set(title=title,xlabel='Epoch')
            style(ax)
        axes[0].set_ylabel('Training objective')
        axes[1].legend(frameon=False,ncol=2)
        save(fig,'fig16_self_loss')
    if (aggregate/'public_curve.csv').exists():
        d=get('public_curve')
        fig,axes=plt.subplots(1,2,figsize=(9,3.65),sharey=True)
        for ax,models,title in zip(axes,[['raw'],['full','no_eye','behavior']],['ATCNet','Frozen ATCNet with front end']):
            for m,c in zip(models,colors):
                sub=d.loc[d.model==m].groupby('epoch').validation_accuracy.mean()
                ax.plot(sub.index,100*sub,'o-',label=m.replace('_',' '),color=c,ms=3)
            ax.set(title=title,xlabel='Epoch')
            ax.legend(frameon=False,fontsize=8)
            style(ax)
        axes[0].set_ylabel('Validation accuracy (%)')
        save(fig,'fig17_public_validation')
    groups=[('enhanced','Four actions / robust', ['S7:S1','S6:S5','S5:S1','S3:S2','S4:S1']),
            ('test','Left vs right / cross-session',['full:raw','full:fixed_freq','full:no_space','full:shared','full:precue','full:no_aug','full:no_eye'])]
    groups=[x for x in groups if (aggregate/(x[0]+'_paired.csv')).exists()]
    if not groups:raise ValueError('No aggregate paired statistics available')
    fig,axes=plt.subplots(1,len(groups),figsize=(5.7*len(groups),4.25),squeeze=False)
    for ax,(part,title,contrasts) in zip(axes[0],groups):
        d=get(part+'_paired').set_index(['to','ref'])
        for i,k in enumerate(contrasts):
            x=d.loc[tuple(k.split(':'))]
            ax.plot([x.low,x.high],[i,i],lw=1.8,color=colors[0])
            ax.scatter(x.change,i,c=colors[1],s=28,zorder=3)
        ax.axvline(0,color='#939da4',lw=1,ls='--')
        ax.set_yticks(range(len(contrasts)),[k.replace(':',' − ').replace('_',' ') for k in contrasts])
        ax.invert_yaxis()
        ax.set(title=title,xlabel='Accuracy difference (percentage points), 95% CI')
        ax.margins(y=.12)
    save(fig,'fig18_subject_bootstrap')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--aggregate',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    draw(args.aggregate,args.output)
