"""Validate complete runs; aggregate random draws within images, not as independent images."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd


def summarize(root):
    cfg=json.loads((root/'config.json').read_text())
    if not cfg['completed'] or not cfg['calibration_frozen']:
        raise ValueError('Run not completed or calibration not frozen')
    df=pd.read_csv(root/'eval.csv')
    ids=cfg['eval_ids'];methods=cfg['methods'];budgets=cfg['eval_budgets'];seeds=cfg['draw_seeds']
    if cfg['mode']=='full' and (len(ids)!=1000 or budgets!=[8,10,14,20,40]):raise ValueError('Full run shape mismatch')
    keys=['sample','method','budget','draw_seed']
    expected={(i,m,b,s) for i in ids for m in methods for b in budgets for s in (seeds if m.startswith('multistart') else seeds[:1])}
    if df.duplicated(keys).any() or set(df[keys].itertuples(index=False,name=None))!=expected:raise ValueError('Missing/duplicate cells')
    if not (df.total_map_calls==df.budget).all() or not (df.init_map_calls+df.solver_map_calls+df.final_check_calls==df.budget).all():raise ValueError('NFE mismatch')
    if not np.isfinite(df[['rel_residual','abs_residual','batch_seconds']]).all().all():raise ValueError('Nonfinite results')
    if not (df.groupby('sample').target.nunique()==1).all():raise ValueError('Inconsistent targets')
    df['correct']=(df.prediction==df.target).astype(int)
    # Batch timing occurs once per batch per method/draw/budget.
    tm=df.groupby(['method','budget','draw_seed','batch']).batch_seconds.agg(['min','max'])
    if not (tm['min']==tm['max']).all():raise ValueError('Inconsistent batch timing')
    tm=tm['min'].groupby(['method','budget','draw_seed']).sum().groupby(['method','budget']).mean()/len(ids)
    per=df.groupby(['sample','method','budget'],as_index=False)[['rel_residual','abs_residual','correct','success_rel']].mean()
    summary=per.groupby(['method','budget'])[['rel_residual','abs_residual','correct','success_rel']].mean()
    summary['seconds_per_image']=tm
    summary.to_csv(root/'summary.csv')
    per.to_csv(root/'per_image.csv',index=False)
    rows=[];rng=np.random.default_rng(20261206)
    for b in budgets:
        p=per[per.budget==b].pivot(index='sample',columns='method',values='rel_residual')
        a=p['feedback_cross'].to_numpy()
        for control in ('zero','static_cross','multistart2','multistart4'):
            c=p[control].to_numpy();base=c.mean()
            if base<=0:raise ValueError('Zero baseline mean; relative reduction undefined')
            v=100*(1-a.mean()/base)
            idx=rng.integers(0,len(a),size=(2000,len(a)))
            denom=c[idx].mean(1);bs=100*(1-a[idx].mean(1)/np.maximum(denom,1e-30))
            rows.append(dict(budget=b,control=control,relative_residual_reduction_percent=v,
                paired_bootstrap_95_low=np.quantile(bs,.025),paired_bootstrap_95_high=np.quantile(bs,.975),
                paired_win_fraction=np.mean(a<c)))
    comparisons=pd.DataFrame(rows);comparisons.to_csv(root/'comparisons.csv',index=False)
    print(summary.to_string());print('\nPRIMARY B=10\n',comparisons[comparisons.budget==10].to_string(index=False))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(6.6,3.8))
    names={'zero':'Zero','feedback_cross':'RFI-cross','static_cross':'Static-cross','multistart2':'Multistart-2','multistart4':'Multistart-4'}
    for m in methods:
        q=summary.loc[m].sort_index();ax.plot(q.index,q.rel_residual,marker='o',label=names[m])
    ax.set_yscale('log');ax.set_xlabel('Total implicit-map evaluations');ax.set_ylabel('Mean relative residual');ax.grid(alpha=.22);ax.legend(frameon=False);fig.tight_layout()
    fig.savefig(root/'multistart_comparison.png',dpi=300);fig.savefig(root/'multistart_comparison.pdf');plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('out',type=Path);summarize(p.parse_args().out)
