"""Recreate the ogbn-products supplementary figure from the reported CSV."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p = Path(__file__).resolve().parent
x = pd.read_csv(p/'products_eval_all.csv')
f = x[x.target.isna()].groupby(['model_seed','solver','budget','method']).median(numeric_only=True).reset_index()
v = f[f.solver=='anderson05'].groupby(['budget','method']).relative_residual.mean().unstack()
r = f[f.solver=='anderson05'].pivot(index=['model_seed','budget'],columns='method',values='relative_residual')
red = 100*(1-r.rfi_graph/r.static_graph)
mean,lo,hi = red.groupby('budget').mean(),red.groupby('budget').min(),red.groupby('budget').max()
plt.rcParams.update({'font.size':8,'axes.labelsize':8,'axes.titlesize':9,'legend.fontsize':7,'pdf.fonttype':42})
fig,ax=plt.subplots(1,2,figsize=(6.6,1.58),layout='constrained')
colors={'zero':'#757575','learned2':'#0072B2','static_graph':'#D55E00','rfi_local':'#CC79A7','rfi_graph':'#009E73'}
labels={'zero':'Zero','learned2':'Learned2','static_graph':'Static-graph','rfi_local':'RFI-local','rfi_graph':'RFI-graph'}
for m in colors:
    ax[0].plot(v.index,v[m],marker='o',ms=2.8,lw=1.15,color=colors[m],label=labels[m])
ax[0].set_yscale('log');ax[0].set_xticks([4,8,16,32]);ax[0].set_xlabel('Total NFE');ax[0].set_ylabel('Mean relative residual');ax[0].legend(ncol=2,frameon=False,loc='upper right');ax[0].grid(alpha=.17)
ax[1].bar(mean.index.astype(str),mean,color=['#009E73' if a>0 else '#D55E00' for a in mean],width=.55)
ax[1].errorbar(mean.index.astype(str),mean,yerr=[mean-lo,hi-mean],fmt='none',ecolor='#333333',capsize=2,lw=.8)
ax[1].axhline(0,color='#444444',lw=.8);ax[1].set_xlabel('Total NFE');ax[1].set_ylabel('Residual reduction (%)');ax[1].grid(axis='y',alpha=.17)
fig.savefig(p.parent/'SUPPLEMENT/products_curve.pdf');plt.close(fig)
