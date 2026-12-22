"""Recompute the retrospective averaging checks and the figures in averaging_study.html."""
from .v3_report import load, OUT, PLANS, COST, NAMES
from .zo_overlay import B, INK, background, panel
from bpe_replay.zo_objectives import exact_synthetic_objective
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import csv

PNG=OUT/'png/averaging'
PNG.mkdir(exist_ok=True,parents=True)
score=exact_synthetic_objective()
def missing(p):
    return score(p,0)

def read_controls():
    with np.load(OUT.parent/'no_sampling/comparison.npz') as a, np.load(OUT.parent/'lp_visits.npz') as b:
        np.testing.assert_array_equal(a['methods'],b['methods'])
        np.testing.assert_array_equal(a['seeds'],b['seeds'])
        paths=a['paths'][list(a['modes']).index('sampled')]
        loss=b['missing'][list(b['modes']).index('sampled'),:,0]
        return a['seeds'], a['methods'], paths, loss

def checks(seeds,methods,paths,loss,runs):
    rows=[]
    for j,m in enumerate(methods):
        for window in (slice(None,25),slice(None,125),slice(None,500),slice(None),slice(-500,None)):
            for i,seed in enumerate(seeds):
                p=paths[j,i,window]
                ok=loss[j,i,window]==0
                for name,q in [('all',p),('misses',p[~ok]),('hits',p[ok])]:
                    if not len(q):continue
                    a=q.mean(0)
                    rows.append([m,seed,1 if window.start is None else 1501,window.stop or 2000,
                                 name,len(q),*a,missing(a)])
            print(m,window, 'ever hit', (loss[j,:,window]==0).any(1).sum())
    for key in PLANS:
        matches=[]
        for r in runs:
            q=r[key+'_proposals']
            a=q.mean(0)
            np.testing.assert_allclose(a,np.average(r[key],axis=0,weights=PLANS[key]),atol=1e-12)
            matches.append(missing(a))
            rows.append([NAMES[key],r['seed'],1,2000,'proposals',len(q),*a,matches[-1]])
        print(key,matches)
    with (OUT/'html/averaging_checks.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['method','seed','first_budget','last_budget','subset','count','garden','sailing','weather','missing_at_mean'])
        w.writerows(rows)

def figure(seeds,p,loss):
    fig,axes=plt.subplots(2,5,figsize=(16,7.5))
    fig.subplots_adjust(top=.80,left=.018,right=.982,bottom=.095,wspace=.08,hspace=.13)
    grid=background('synthetic_exact')
    fig.suptitle('Can the wrong V2 mixtures average to the right vocabulary?',fontsize=19,weight='bold',color=INK,y=.98)
    colors=['#f6bd36','#eb76cb','#fff']
    labels=['Individual misses','Mean of misses','Mean of all 2,000 estimates']
    markers=['o','D','+']
    fig.legend(handles=[Line2D([],[],marker=marker,color=c if marker!='+' else INK,ls='',
                      ms=s,mec=INK,mew=2 if marker=='+' else .7,label=label)
                    for marker,c,label,s in zip(markers,colors,labels,[6,9,12])],
               loc='upper center',bbox_to_anchor=(.5,.919),ncol=3,frameon=False,fontsize=12)
    for ax,seed,path,l in zip(axes.flat,seeds,p,loss):
        panel(ax,grid,('Garden','Sailing','Weather'))
        for label in ax.texts:label.set_visible(False)
        ax.set(xlim=(.285,.54),ylim=(.066,.292))
        outside=path[l>0]
        avg=outside.mean(0)
        ax.scatter(*(outside@B).T,s=14,fc=colors[0],ec='none',alpha=.28,zorder=5)
        ax.scatter(*(avg@B),marker='D',s=118,fc=colors[1],ec=INK,lw=.9,zorder=8)
        for c,lw in [(INK,4),('white',2)]:
            ax.scatter(*(path.mean(0)@B),marker='+',s=220,c=c,lw=lw,zorder=9)
        label='exact' if missing(avg)==0 else '1 missing'
        ax.set_title(f'{seed}   /   {label}',size=12,color=INK,weight='bold')
    fig.text(.5,.045,'Titles score the diamond using full-panel BPE. The white contour approximates zero mismatch. Means include points beyond this zoom.',ha='center',color=INK,fontsize=11)
    fig.savefig(PNG/'misses.png',dpi=155)
    plt.close(fig)

if __name__=='__main__':
    seeds,methods,paths,loss=read_controls()
    runs=load()
    j=list(methods).index('V2')
    np.testing.assert_array_equal(paths[j],[r['fixed1'] for r in runs])
    checks(seeds,methods,paths,loss,runs)
    figure(seeds,paths[j],loss[j])
