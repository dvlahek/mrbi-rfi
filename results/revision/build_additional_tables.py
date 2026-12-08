"""Generate the additional graph and training exhibits from recorded CSVs."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
GRAPH = pd.read_csv(ROOT / 'ignn_test_all.csv')
FIT = pd.read_csv(ROOT / 'ignn_calibration_all.csv')
TRAIN = pd.read_csv(ROOT / 'mdeq_training_all.csv')
FINAL = pd.read_csv(ROOT / 'mdeq_training_final.csv')
METHODS = dict(zip(['zero','picard2','learned2','static_graph','rfi_local','rfi_graph'],
                   ['Zero','Picard2','Learned2','Static-graph','RFI-local','RFI-graph']))
TMETHODS = dict(zip(['zero','learned2','static_cross','matched_local','feedback_cross'],
                    ['Zero','Learned2','Static-cross','RFI-local*','RFI-cross']))
# First average numerical results over repetitions of a model, then over models.
fixed = GRAPH[GRAPH.target.isna()].groupby(['model_seed','solver','budget','method']).agg(
    rr=('relative_residual','mean'),acc=('accuracy','mean'),ms=('seconds','median')).reset_index()
target = GRAPH[GRAPH.target.notna()].groupby(['model_seed','solver','target','method']).agg(
    rr=('relative_residual','mean'),acc=('accuracy','mean'),nfe=('total_nfe','mean'),
    spmm=('total_spmm','mean'),ms=('seconds','median')).reset_index()
fm = fixed.groupby(['solver','budget','method']).mean(numeric_only=True)
tm = target.groupby(['solver','target','method']).mean(numeric_only=True)
assert len(GRAPH)==648 and len(FIT)==18 and len(TRAIN)==75 and len(FINAL)==25
assert (GRAPH.loc[GRAPH.target.notna(),'target_success']==1).all()

def fmt(v, n=2):
    return f'{v:.{n}f}'

def write(name,txt):
    (ROOT/name).write_text(txt,encoding='utf8')

def rows(values):
    return '\n'.join(' & '.join(str(x) for x in line)+r' \\' for line in values)+'\n'

# Main tables: explicitly separate fixed-budget residual/accuracy from the target run.
f8, f4, t1 = fm.loc['anderson05',8],fm.loc['anderson05',4],tm.loc['anderson05',.001]
lines=[]
for m,n in METHODS.items():
    x,y,v=f8.loc[m],f4.loc[m],t1.loc[m]
    rr,acc,nfe=fmt(x.rr,6),fmt(y.acc*100),f'{v.nfe:.2f}'.rstrip('0').rstrip('.')
    if m=='rfi_graph': rr,acc,nfe=[r'\textbf{'+a+'}' for a in (rr,acc,nfe)]
    lines.append([n,rr,acc,nfe,f'{v.spmm:.2f}'.rstrip('0').rstrip('.'),fmt(1000*v.ms)])
write('table_ignn.tex',r'''\begin{table}[t]
\revisionexhibitcolor
\centering
\revisionexhibitcaption{Node classification on ogbn-arxiv with Anderson05. Results are averaged over three trained graph models.}
\label{tab:ignn_main}
\scriptsize
\setlength{\tabcolsep}{2.8pt}
\begin{tabular}{lrrrrr}
\toprule
 & 8 NFE & 4 NFE & \multicolumn{3}{c}{Tolerance $10^{-3}$} \\
\cmidrule(lr){4-6}
Initialization & Residual & Acc. (\%) & NFE & SpMM & ms \\
\midrule
'''+rows(lines)+r'''\bottomrule
\end{tabular}
\par\vspace{2pt}\parbox{\columnwidth}{\scriptsize Time denotes the mean within-model median online time. SpMM includes graph features. All methods reach the tolerance; reference accuracy is 66.16\%. Calibration is reported separately.}
\end{table}
''')
lines=[]
for m,n in TMETHODS.items():
    x=FINAL[FINAL.method==m]; a=100*x.common_accuracy
    nfe,cont=fmt(x.solve_nfe.mean(),3),fmt(x.continuation_nfe.mean()/1000)
    if m=='feedback_cross': nfe,cont=[r'\textbf{'+b+'}' for b in (nfe,cont)]
    lines.append([n,f'${a.mean():.2f}\\pm {a.std():.2f}$',nfe,cont])
write('table_training.tex',r'''\begin{table}[t]
\revisionexhibitcolor
\centering
\revisionexhibitcaption{MDEQ training on CIFAR-10 from random weights with a common two-epoch warm-up and three further epochs. Results over five seeds.}
\label{tab:training_main}
\scriptsize
\setlength{\tabcolsep}{2.8pt}
\begin{tabular}{lrrr}
\toprule
Initialization & Accuracy (\%) & Solver NFE & Cont. NFE ($10^3$) \\
\midrule
'''+rows(lines)+r'''\bottomrule
\end{tabular}
\par\vspace{2pt}\parbox{\columnwidth}{\scriptsize Accuracy (mean $\pm$ SD) uses the common solver with 80 evaluations. Continuation NFE includes calibration and tracked forward calls, but not the common warm-up or backward-pass arithmetic.}
\end{table}
''')
# All graph fixed-budget cells, not only those with a favorable result.
lines=[]
for sol in ['anderson05','picard']:
    for m,n in METHODS.items():
        x=[fm.loc[sol,b,m] for b in [4,8,16,32]]
        lines.append(['Anderson05' if sol=='anderson05' else 'Picard',n]+[f'{v.rr:.3e}' for v in x]+[fmt(v.acc*100) for v in x])
write('sup_ignn_fixed.tex',r'''\begin{center}
\small
\captionof{table}{All fixed-budget graph comparisons, averaged over the three models. Relative residual (left) and test accuracy in percent (right).}
\begin{adjustbox}{max width=\linewidth}
\begin{tabular}{llrrrrrrrr}
\toprule
 & & \multicolumn{4}{c}{Relative residual} & \multicolumn{4}{c}{Accuracy (\%)} \\
Solver & Initializer & 4 & 8 & 16 & 32 & 4 & 8 & 16 & 32 \\
\midrule
'''+rows(lines)+r'''\bottomrule
\end{tabular}
\end{adjustbox}
\end{center}
''')
lines=[]
for sol in ['anderson05','picard']:
    for tol in [.01,.001]:
        for m,n in METHODS.items():
            v=tm.loc[sol,tol,m]
            lines.append(['Anderson05' if sol=='anderson05' else 'Picard',f'$10^{{{(-2 if tol==.01 else -3)}}}$',n,fmt(v.nfe),fmt(v.spmm),f'{v.rr:.3e}',fmt(v.acc*100),fmt(1000*v.ms)])
write('sup_ignn_target.tex',r'''\begin{center}
\small
\captionof{table}{All graph time-to-target comparisons. NFE, SpMM, residual and test accuracy are averaged across the three models. Times are the means of within-model medians of the three repetitions. All target runs succeeded.}
\begin{tabular}{lllrrrrr}
\toprule
Solver & Target & Initializer & NFE & SpMM & Residual & Acc. (\%) & Time (ms) \\
\midrule
'''+rows(lines)+r'''\bottomrule
\end{tabular}
\end{center}
''')
lines=[]
for m,n in TMETHODS.items():
    for _,v in FINAL[FINAL.method==m].sort_values('seed').iterrows():
        lines.append([n,int(v.seed),fmt(v.common_accuracy*100),fmt(v.solve_nfe,3),int(v.continuation_nfe),int(v.total_train_nfe),fmt(v.continuation_seconds)])
write('sup_training_seeds.tex',r'''\begin{center}
\small
\captionof{table}{All five-seed training results. Continuation NFE includes calibration and tracked forward evaluations, while total NFE also includes the common warm-up. The elapsed time for zero, seed 4, includes a system interruption and is retained.}
\begin{tabular}{lrrrrrr}
\toprule
Method & Seed & Accuracy (\%) & Solver NFE & Cont. NFE & Total NFE & Cont. (s) \\
\midrule
'''+rows(lines)+r'''\bottomrule
\end{tabular}
\end{center}
''')
