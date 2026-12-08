from pathlib import Path
import zipfile,io,json
import pandas as pd
import numpy as np
P=Path(__file__).resolve().parent
rows=[]; detailed=[]
for system,filename in [('ogbn-arxiv','directional_arxiv_s0_full_02.zip'),('ogbn-products','directional_products_results.zip'),('CIFAR-10','directional(1).csv'),('ImageNet','directional(2).csv')]:
 if filename.endswith('.zip'):
  with zipfile.ZipFile(P/filename) as z:
   data=pd.concat([pd.read_csv(io.BytesIO(z.read(n))) for n in z.namelist() if n.endswith('directional.csv') and z.getinfo(n).file_size>0],ignore_index=True)
 else: data=pd.read_csv(P/filename)
 for cohort,d in data.groupby('cohort'):
  x=d[d.eligible==1].copy(); assert len(x)>0
  x['gamma_est']=(x.q**2+x.b**2-x.e**2)/(2*x.q*x.b)
  x['gamma_lo']=((x.q**2+x.b**2-(x.e+x.a)**2)/(2*x.q*x.b)).clip(-1,1)
  x['gamma_hi']=((x.q**2+x.b**2-np.maximum(x.e-x.a,0)**2)/(2*x.q*x.b)).clip(-1,1)
  x['system']=system; detailed.append(x)
  row=dict(system=system,cohort=cohort,total=len(d),eligible=len(x),strict_reference=int((x.reference_rr<=1e-5).sum()),**x[['q','b','a','e','bound','gamma_est','gamma_lo','gamma_hi','reference_rr']].mean().to_dict(),max_identity_error=x.identity_error.max(),positive_cosine=int((x.gamma_lo>0).sum()),e_plus_a_lt_q=int((x.e+x.a<x.q).sum()),e_lt_1=int((x.e<1).sum()),q_ge_1_e_lt_1=int(((x.q>=1)&(x.e<1)).sum()),bound_lt_1=int((x.bound<1).sum()),residual_reduction_ratio_means=1-x.final_rfi_rr.mean()/x.final_static_rr.mean(),residual_reduction_mean_paired=(1-x.final_rfi_rr/x.final_static_rr).mean(),state_error_reduction_ratio_means=1-x.e.mean()/x.static_error_ratio.mean())
  rows.append(row)
pd.DataFrame(rows).to_csv(P/'directional_summary.csv',index=False)
pd.concat(detailed,ignore_index=True).to_csv(P/'directional_eligible.csv',index=False)
rows=[]
for fn in ['precision_imagenet_full.zip','fp64_cifar_full.zip']:
 with zipfile.ZipFile(P/fn) as z:
  for n in z.namelist():
   if not n.endswith('.csv'):continue
   d=pd.read_csv(io.BytesIO(z.read(n))); x=d[d.paired==1]
   row=dict(system=d.dataset.iloc[0],study='fp64' if 'fp64' in n else 'broyden',total=len(d),paired=len(x),strict=int(d.strict.sum()))
   for col in ['old_rr','new_rr','original_reference_rr','refined_fp32_rr','refined_fp64_rr','map_difference_old','map_difference_new','movement_over_old_ref','movement_over_old_delta']:
    if col in d:row[col+'_mean']=x[col].mean();row[col+'_max']=x[col].max();row[col+'_median']=x[col].median()
   for pre in ['old','new','fp64']:
    if pre+'_q' not in x:continue
    for k in ['q','b','a','e','gamma']:row[pre+'_'+k]=x[pre+'_'+k].mean()
    row[pre+'_positive_gamma']=int((x[pre+'_gamma']>0).sum());row[pre+'_e_lt_1']=int((x[pre+'_e']<1).sum());row[pre+'_q_ge_1_e_lt_1']=int(((x[pre+'_q']>=1)&(x[pre+'_e']<1)).sum());row[pre+'_max_squared_identity']=x[pre+'_squared_identity_error'].max()
   if 'refined_fp64_rr' in x:row['fp64_target']=int((x.refined_fp64_rr<=1e-7).sum())
   rows.append(row)
pd.DataFrame(rows).to_csv(P/'precision_summary.csv',index=False)
