"""Reconstruct vector plots from the supplied aggregate results."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path(__file__).parent
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'grid.alpha':.22,'axes.grid':True,'lines.linewidth':1.35})
style={'zero':('Zero','#626262','o','--'),'learned2':('Learned2','#D17A00','s','-.'),'static_cross':('Static-cross','#8C599F','^',':'),'feedback_cross':('RFI-cross','#0072B2','D','-'),'matched_local':('RFI-local*','#32936F','x','--'),'static_graph':('Static-graph','#8C599F','^',':'),'rfi_graph':('RFI-graph','#0072B2','D','-'),'rfi_local':('RFI-local','#32936F','x','--')}
c=pd.read_csv(p/'cifar_summary.csv');im=pd.read_csv(p/'imagenet_summary.csv').query("solver=='anderson05'");g=pd.read_csv(p/'ignn_test_all.csv');g=g[(g.solver=='anderson05')&g.target.isna()].groupby(['budget','method'],as_index=False).relative_residual.mean().rename(columns={'relative_residual':'rel_residual'})
def curve(ax,d,m,metric='rel_residual',scale=1):
    z=d[d.method==m].sort_values('budget');assert len(z)>0
    label,col,marker,ls=style[m];ax.plot(z.budget,z[metric]*scale,label=label,color=col,marker=marker,linestyle=ls,markersize=3.4,markerfacecolor=col if m in ('feedback_cross','rfi_graph') else 'white',linewidth=1.65 if m in ('feedback_cross','rfi_graph') else 1.15)
ms=pd.read_csv(p/'multistart'/'summary.csv')
style.update({'multistart2':('Multistart-2','#D55E00','v','--'),'multistart4':('Multistart-4','#CC79A7','P','-.')})
fig,axs=plt.subplots(1,3,figsize=(7.1,2.4),layout='constrained')
for ax,d,title,static,rfi in zip(axs,[c,im,g],['(a) CIFAR-10','(b) ImageNet','(c) ogbn-arxiv'],['static_cross','static_cross','static_graph'],['feedback_cross','feedback_cross','rfi_graph']):
    for m in ['zero','learned2',static,rfi]:curve(ax,d,m)
    ax.set_title(title,fontsize=8.5,fontweight='semibold');ax.set_yscale('log');ax.set_xticks(sorted(d.budget.unique()));ax.set_xlabel('Total NFE');ax.legend(loc='lower left' if title=='(b) ImageNet' else 'upper right',fontsize=5.8,frameon=False,handlelength=1.8,borderpad=.15,labelspacing=.25)
axs[0].set_ylabel('Mean relative residual')
axs[0].legend(loc='lower left',fontsize=5.7,frameon=False,handlelength=1.5,borderpad=.15,labelspacing=.20)
axs[0].set_xticks(sorted(c.budget.unique()));axs[0].tick_params(axis='x',labelsize=6)
fig.savefig(p/'budget_curve.pdf');fig.savefig(p/'budget_curve_marked.pdf');plt.close(fig)
# Preserve the former CIFAR accuracy panel in the supplement, including the matched local control.
fig,axs=plt.subplots(1,2,figsize=(7.1,2.4),layout='constrained')
for m in ['zero','learned2','static_cross','matched_local','feedback_cross']:
    curve(axs[0],c,m);curve(axs[1],c,m,'correct',100)
axs[0].set_yscale('log');axs[0].set_ylabel('Mean relative residual');axs[1].set_ylabel('Top-1 accuracy (%)')
axs[0].tick_params(axis="x",labelrotation=35)
for ax in axs:ax.set_xticks(sorted(c.budget.unique()));ax.set_xlabel('Total NFE')
axs[0].legend(frameon=False,fontsize=7);fig.savefig(p/'sup_cifar_curve.pdf');plt.close(fig)
