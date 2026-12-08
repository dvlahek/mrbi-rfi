"""Generate supplementary tables and vector figures from aggregate records.
Run in the supplement directory. No model evaluation or invented image-level data.
"""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path(__file__).parent
labels={'zero':'Zero','learned1':'Learned1','learned2':'Learned2','picard1':'Picard correction','picard2':'Picard2','static_cross':'Static-cross','feedback_cross':'RFI-cross','matched_local':'RFI-local*','feedback_local':'Feedback-local','feedback_half':'Feedback-half','beta':'Scalar','feedback':'RFI','rfi':'Nominal RFI','rms':'RMS','multi':'Multiscale','conv_initializer':'Conv. initializer','hyperdeq_adapted':'HyperDEQ-adapt.','feedback_hyper':'Feedback-Hyper','conv_pilot':'Conv. (1024 steps)','hyper_pilot':'HyperDEQ (1024 steps)','v1_base':'v1 base','v1_hybrid':'v1 hybrid','v1_1_base':'v1.1 base','v1_1_hybrid':'v1.1 hybrid','historical':'MRBI','multistart_F':'F-capped','multistart_FJ':'F+J-capped','anderson05':'Anderson05','fixed_point':'Fixed-point','broyden':'Broyden','learned':'Learned solver'}
label=lambda m: labels.get(m,m.replace('_',' ').capitalize())

def read(n): return pd.read_csv(p/n)
def write(n,s): (p/n).write_text(s+'\n')
def latex(v): return str(v).replace('&',r'\&').replace('%',r'\%').replace('_',r'\_')
def table(caption,headers,rows,fmt=None):
    n=len(headers);fmt=fmt or 'l'+'r'*(n-1)
    return '\\begin{center}\n\\small\n\\captionof{table}{'+caption+'}\n\\begin{adjustbox}{max width=\\linewidth}\n\\begin{tabular}{'+fmt+'}\n\\toprule\n'+' & '.join(headers)+r' \\'+'\n\\midrule\n'+'\n'.join(' & '.join(map(str,row))+r' \\' for row in rows)+'\n\\bottomrule\n\\end{tabular}\n\\end{adjustbox}\n\\end{center}\n'
def triplet(row): return f'{row.rel_residual:.5g} / {100*row.correct:.1f} / {100*row.success_rel:.1f}'
def matrix(df, caption, methods=None):
    b=sorted(df.budget.unique()); methods=methods or list(df.method.unique())
    rows=[]
    for m in methods:
        a=df[df.method==m].set_index('budget'); assert len(a)==len(b)
        rows.append([label(m)]+[triplet(a.loc[v]) for v in b])
    return table(caption,['Method']+list(map(str,b)),rows)
# all primary/secondary fixed-budget means, full precision in the data files
c=read('cifar_summary.csv');im=read('imagenet_summary.csv');hy=read('hyper_summary.csv');sc=read('scalar_summary.csv')
orders=['zero','picard2','learned1','learned2','static_cross','feedback_half','feedback_local','matched_local','feedback_cross']
write('sup_cifar.tex',matrix(c,'CIFAR-10 main cohort, Anderson05 (1,000 images). Each cell gives residual / accuracy (\\%) / success (\\%).',orders))
write('sup_imagenet.tex','\n'.join(matrix(im[im.solver==s],f'ImageNet validation cohort, {label(s)} (1,000 images). Residual / accuracy (\\%) / success (\\%).',['zero','learned2','static_cross','feedback_local','matched_local','feedback_cross']) for s in ['anderson05','fixed_point']))
# Correct solver metadata in accompanying supplemental CSV as well.
hy['solver']=np.where(hy.method.isin(['hyperdeq_adapted','feedback_hyper','hyper_pilot']),'learned','anderson05')
old=read('supplement_hyper_all.csv');old['solver']=np.where(old.method.isin(['hyperdeq_adapted','feedback_hyper','hyper_pilot']),'learned','anderson05');# Input metadata already uses the corresponding solver labels.
rows=[]
for m in ['zero','learned2','matched_local','feedback_cross','conv_pilot','hyper_pilot','conv_initializer','hyperdeq_adapted','feedback_hyper']:
    a=hy[hy.method==m].set_index('budget');rows.append([label(m),label(a.solver.iloc[0])]+[triplet(a.loc[b]) for b in sorted(a.index)])
write('sup_hyper.tex',table('CIFAR-10 learned-solver cohort (1,000 images). Residual / accuracy (\\%) / success (\\%).',['Method','Solver','8','10','14','20'],rows,'llrrrr'))
rows=[]
for cond in ['clean','noise','contrast','blur']:
    for m in ['zero','picard1','beta','learned2','matched_local','feedback_cross']:
        a=sc[(sc.condition==cond)&(sc.method==m)].set_index('budget');rows.append([cond.capitalize(),label(m)]+[triplet(a.loc[b]) for b in [8,10,20]])
write('sup_scalar.tex',table('Frozen scalar comparison on 512 CIFAR-10 images. Each cell gives residual / accuracy (\\%) / success (\\%).',['Condition','Method','8','10','20'],rows,'llrrr'))
# dense
h=read('historical_audit_summary.csv');rows=[]
for fam in ['gaussian','goe']:
 for m in ['v1_base','v1_hybrid','v1_1_base','v1_1_hybrid']:
  for arm in ['historical','multistart_F','multistart_FJ']:
   a=h[(h.family==fam)&(h.paired_method==m)&(h.arm==arm)].iloc[0];rows.append([fam.capitalize(),label(m),label(arm),f'{100*a.success:.2f}',f'{a.total_F:.1f}',f'{a.total_J:.2f}',f'{a.svd_calls:.2f}',f'{a.solver_attempts:.2f}',f'{a.objective_calls:.1f}',f'{1000*a.seconds:.3f}'])
write('sup_historical.tex',table('Complete paired resource-limit comparison (160 inputs per regime and MRBI policy). Counts and CPU times are per input.',['Regime','Policy','Arm','Success (\\%)','$F$','$J$','SVD','Attempts','Obj.','ms'],rows,'lllrrrrrrr'))
w=read('weight_eligible_summary.csv');rows=[[a.family,f'{a.scale:g}',a.eligible_inputs,f'{a.zero_success_percent:.2f}',f'{a.learned2_success_percent:.2f}',f'{a.feedback_success_percent:.2f}'] for a in w.itertuples()]
write('sup_weight.tex',table('Weight initialization, common inputs from eligible matrices only. Success rates in percent.',['Ensemble','Scale','Inputs','Zero','Learned2','RFI'],rows,'lrrrrr'))
d=read('dense_budget_summary.csv');rows=[]
for m in ['zero','learned2','beta','rfi','rms','multi']:
    a=d[d.method==m].set_index('budget');rows.append([label(m)]+[f'{a.loc[b].success_percent:.2f} / {a.loc[b].mean_total_F:.2f} / {a.loc[b].mean_abs_residual:.4g}' for b in [40,80,160]])
write('sup_dense.tex',table('Dense development comparison (640 input--matrix cases). Each cell gives success (\\%) / mean $F$ / mean absolute residual.',['Method','40','80','160'],rows))
m=read('mnist_historical_summary.csv');write('sup_mnist.tex',table('Trained MNIST DEQ, 64 development inputs. All methods reach the tolerance and give identical predictions.',['Method','Final nfev','Total $F$','$J$','ms','Activations'],[[a.method,f'{a.mean_final_nfev:.2f}',f'{a.mean_total_F:.2f}',f'{a.mean_J:.0f}',f'{a.mean_solver_ms:.3f}',a.activations] for a in m.itertuples()]))
# costs
cost=read('calibration_components.csv');costs=[]
for a in cost.itertuples(): costs.append([a.dataset,a.component,f'{a.nfe:,}',f'{a.seconds:.4f}'])
write('sup_cost.tex',table('Measured offline fit components. The same shared fit is not counted again when comparing two methods from that fit.',['Dataset','Fit component','Offline NFE','Seconds'],costs,'llrr'))
# rederive cumulative calibration costs directly from recovered configuration fields
lookup={(a.dataset,a.component):(a.nfe,a.seconds) for a in cost.itertuples()};out=[]
for dataset in ['CIFAR-10','ImageNet']:
    a=lookup[dataset,'Predictor shared fit']; pairs=[('Zero',(0,0),'none'),('Learned2',a,'predictor'),('RFI-cross',tuple(np.add(a,lookup[dataset,'Feedback shared fit'])),'predictor + shared feedback fit'),('RFI-local*',tuple(np.add(a,lookup[dataset,'Matched-local fit'])),'predictor + matched-local fit')]
    if dataset=='CIFAR-10':pairs += [('Scalar',tuple(np.add(a,lookup[dataset,'Scalar fit'])),'predictor + scalar fit'),('Conv. / HyperDEQ-adapt.',lookup[dataset,'HyperDEQ (4000 steps) shared fit'],'shared training run')]
    for method,(n,t),scope in pairs:out.append([dataset,method,int(n),float(t),round(float(t),2),scope])
new=pd.DataFrame(out,columns=['dataset','method_or_shared_fit','total_nfe','seconds','seconds_rounded','scope'])
old=read('calibration_cost_verified.csv');chk=new.merge(old,on=['dataset','method_or_shared_fit'],suffixes=('_new','_old'));assert len(chk)==len(old)==len(new);assert (chk.total_nfe_new==chk.total_nfe_old).all();assert np.allclose(chk.seconds_rounded_new,chk.seconds_rounded_old)
new.to_csv(p/'reconstructed_calibration_cost.csv',index=False)
scalar=new[(new.dataset=='CIFAR-10')&(new.method_or_shared_fit=='Scalar')].iloc[0]
pd.DataFrame([['CIFAR-10','Predictor (Learned2)',21504,lookup['CIFAR-10','Predictor shared fit'][1],'recorded fit configuration (text)'],['CIFAR-10','Scalar fit increment',21504,25.3706223,'frozen scalar-confirmation code and validation record'],['CIFAR-10','Scalar cumulative',int(scalar.total_nfe),scalar.seconds,'sum of unrounded components']],columns=['dataset','component','total_nfe','seconds','source']).to_csv(p/'reconstructed_scalar_calibration_cost.csv',index=False)
# target
tr=read('target_summary.csv').merge(read('target_image_success.csv'),on=['solver','target_relative','method'],validate='one_to_one');rows=[]
for sol in ['anderson05','broyden']:
 for t in [.01,.001]:
  for m in ['zero','learned2','matched_local','feedback_cross']:
   a=tr[(tr.solver==sol)&(tr.target_relative==t)&(tr.method==m)].iloc[0];rows.append([label(sol),f'$10^{{{int(np.log10(t))}}}$',label(m),f'{a.total_map_calls:.3f}',f'{1000*a.batch_seconds:.3f}',f'{a.batch_success*100:.3f}',f'{a.image_success_percent:.3f}'])
write('sup_target.tex',table('Time to target (32 batches, three repetitions). Times are per batch; NFE includes the final check.',['Solver','Target','Method','NFE','ms','Batch (\\%)','Image (\\%)'],rows,'lllrrrr'))
tim=read('fixed_budget_timing_reported.csv');rows=[]
for coh,sol,b in [('ImageNet','anderson05',10),('ImageNet','anderson05',20),('ImageNet','anderson05',27),('Hyper-1000','anderson05',10),('Scalar-512 clean','anderson05',10)]:
 a=tim[(tim.cohort==coh)&(tim.budget==b)].set_index('method');vals=[f'{a.loc[m].mean_batch_ms:.3f}' if m in a.index else '--' for m in ['zero','learned2','matched_local','feedback_cross','conv_initializer','hyperdeq_adapted','beta','picard1']];rows.append([coh,b]+vals)
write('sup_timing.tex',table('Available synchronized fixed-budget batch times (ms). HyperDEQ-adapt. uses the learned solver.',['Cohort','NFE','Zero','Learned2','Local*','Cross','Conv.','Hyper','Scalar','Picard'],rows,'lrrrrrrrrr'))
# scale
s=read('mdeq_scale_summary.csv');rows=[[label(a.method),f'{a.cal8:.6f}',f'{a.cal32:.6f}',f'{a.cal256:.6f}'] for a in s.itertuples()]
write('sup_scales.tex',table('Mean relative residual across noise, contrast and blur, 128 development images at 10 NFE.',['Method','8 images','32 images','256 images'],rows))
# stats
st=read('paired_controls_holm.csv');rows=[]
def pval(v):
 if v>=.001:return f'{v:.4f}'
 a,b=f'{v:.3e}'.split('e');return f'${a}\\times10^{{{int(b)}}}$'
for a in st.itertuples():rows.append([a.cohort,label(a.candidate),label(a.control),f'{a.reduction:.2f}',f'[{a.ci_lo:.2f}, {a.ci_hi:.2f}]',f'{a.wins}/{a.n}',pval(a.p),pval(a.p_holm)])
write('sup_stats.tex',table('Prespecified paired comparisons at ten evaluations. Confidence intervals are unadjusted.',['Cohort','Candidate','Control','Red. (\\%)','95\\% CI','Wins','$p$','$p_{\\rm Holm}$'],rows,'lllrrrrr'))
# Figures from summary data only
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'axes.grid':True,'grid.alpha':.22,'lines.linewidth':1.4,'legend.fontsize':8})
style={'zero':('o','--','#777777'),'learned2':('s','-.','#c17b2d'),'static_cross':('^',':','#8d64ad'),'feedback_cross':('D','-','#216a9a'),'matched_local':('x','--','#299467'),'rfi':('D','-','#216a9a'),'beta':('^',':','#8d64ad'),'rms':('o','-.','#299467'),'multi':('v','--','#a74742')}
fig,axs=plt.subplots(2,2,figsize=(7.1,4.35),layout='constrained')
for i,sol in enumerate(['anderson05','fixed_point']):
 for m in ['zero','learned2','static_cross','matched_local','feedback_cross']:
  a=im[(im.solver==sol)&(im.method==m)].sort_values('budget');marker,ls,col=style[m]
  for j,metric in enumerate(['rel_residual','correct']):axs[i,j].plot(a.budget,a[metric]*(100 if j else 1),marker=marker,linestyle=ls,color=col,label=label(m),markersize=4)
 for j,ax in enumerate(axs[i]):
  ax.set_xticks([10,20,27]);ax.set_xlabel('Total NFE');ax.set_title(label(sol));ax.set_ylabel('Top-1 accuracy (%)' if j else 'Mean relative residual');
  if j==0:ax.set_yscale('log')
axs[0,0].legend(frameon=False,loc='upper right');fig.savefig(p/'sup_imagenet_curve.pdf');plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(7.1,2.7),layout='constrained')
for m in ['zero','learned2','beta','rfi','rms','multi']:
 a=d[d.method==m].sort_values('budget');marker,ls,col=style[m]
 axs[0].plot(a.budget,a.success_percent,marker=marker,linestyle=ls,color=col,label=label(m),markersize=4)
 axs[1].plot(a.budget,a.mean_total_F,marker=marker,linestyle=ls,color=col,markersize=4)
for ax,y in zip(axs,['Success (%)','Mean realized NFE']):ax.set_xlabel('Maximum NFE');ax.set_ylabel(y);ax.set_xticks([40,80,160])
axs[0].legend(frameon=False,fontsize=7.5,loc='lower right');fig.savefig(p/'sup_dense_curve.pdf');plt.close(fig)
fig,ax=plt.subplots(figsize=(7.0,2.45),layout='constrained');vals=w[['zero_success_percent','learned2_success_percent','feedback_success_percent']].to_numpy().T
implot=ax.imshow(vals,aspect='auto',vmin=0,vmax=100,cmap='Blues');ax.set_yticks(range(3),['Zero','Learned2','RFI']);ax.set_xticks(range(len(w)),[f'{a.family[:3]}\n{a.scale:g}' for a in w.itertuples()]);ax.grid(False)
for i in range(3):
 for j,v in enumerate(vals[i]):ax.text(j,i,f'{v:.1f}',ha='center',va='center',fontsize=7.5,color='white' if v>65 else 'black')
fig.colorbar(implot,ax=ax,label='Success (%)',shrink=.8);fig.savefig(p/'sup_weight_heatmap.pdf');plt.close(fig)
fig,ax=plt.subplots(figsize=(7,3.0),layout='constrained');display=st.iloc[::-1].reset_index(drop=True);ys=np.arange(len(display));ax.errorbar(display.reduction,ys,xerr=np.vstack([display.reduction-display.ci_lo,display.ci_hi-display.reduction]),fmt='o',color='#216a9a',capsize=3);ax.axvline(0,color='#777777',linewidth=.8);ax.set_yticks(ys,[f'{a.cohort}: {label(a.candidate)} vs {label(a.control)}' for a in display.itertuples()],fontsize=7.5);ax.set_xlabel('Reduction in mean relative residual (%)');ax.grid(axis='y',visible=False);fig.savefig(p/'sup_paired_effects.pdf');plt.close(fig)
print('Supplement generated; all Table V cumulative rounded values verified.')
