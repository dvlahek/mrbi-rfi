"""Shared analysis, provenance, perturbation and archival utilities."""
import csv, json, math, random, time
from pathlib import Path
import numpy as np
import torch
from experiments.rfi_calibration_persistence import aging_ci, logcontrast
from experiments.rfi_adaptive_query_core import cluster_ci
from experiments.rfi_adaptive_query import write_csv, write_json

LEVELS=(0,.01,.03,.05,.10,.15)
DIRECTIONS=tuple(range(91831,91836))
def snapshot(model):
    return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}

def param_drift(model,base,current,prefix):
    names=[k for k,p in model.named_parameters() if k.startswith(prefix)]
    if not names:raise RuntimeError("No matching parameters")
    n=sum(float((current[k].double()-base[k].double()).square().sum()) for k in names)
    d=sum(float(base[k].double().square().sum()) for k in names)
    return math.sqrt(n/max(d,1e-30))

def perturb(model,base,prefix,level,direction):
    names=[k for k,p in model.named_parameters() if k.startswith(prefix)]
    if not names:raise RuntimeError("No perturbation parameters")
    g=torch.Generator().manual_seed(direction)
    noise={k:torch.randn(base[k].shape,generator=g,dtype=torch.float64) for k in names}
    norm=math.sqrt(sum(float(v.square().sum()) for v in noise.values()))
    scale=level*math.sqrt(sum(float(base[k].double().square().sum()) for k in names))/max(norm,1e-30)
    state=dict(base)
    for k in names:state[k]=(base[k].double()+scale*noise[k]).to(base[k].dtype)
    model.load_state_dict(state,strict=True)
    return param_drift(model,base,snapshot(model),prefix)

def mean(v,key):
    return float(np.mean([r[key] for r in v]))

def batch_means(v):
    groups={}
    for r in v:groups.setdefault(int(r["batch"]),[]).append(float(r["final_rr"]))
    return np.array([np.mean(groups[k]) for k in sorted(groups)])

def paired(v,w):
    if [(r["batch"],r["sample"]) for r in v]!=[(r["batch"],r["sample"]) for r in w]:
        raise RuntimeError("Pair mismatch")
    return batch_means(v),batch_means(w)

def analyze(rows,cal,adaptive,controls,out,graph=False):
    groups={}
    for r in rows:groups.setdefault((r["stage"],r["method"],r["age"]),[]).append(r)
    summary=[]
    for (stage,m,age),v in groups.items():
        batches={r["batch"]:r for r in v}
        summary.append(dict(stage=stage,method=m,age=age,n=len(v),mean_final_rr=mean(v,"final_rr"),
            accuracy=mean(v,"correct"),target_success=mean(v,"target_success"),target_calls=mean(v,"target_calls"),
            target_extra_spmm=mean(v,"target_extra_spmm") if graph else 0,
            fixed_batch_seconds=mean(list(batches.values()),"fixed_batch_seconds"),
            target_batch_seconds=mean(list(batches.values()),"target_batch_seconds")))
    contrasts=[]
    for stage in sorted({k[0] for k in groups}):
        for age in ("fresh","stale"):
            for other in controls:
                ka,kb=(stage,adaptive,age),(stage,other,age)
                if ka not in groups or kb not in groups:continue
                a,b=paired(groups[ka],groups[kb])
                lo,hi=cluster_ci(a,b) if not graph else (None,None)
                contrasts.append(dict(stage=stage,contrast=age+"_advantage",comparator=other,
                    estimate=100*(1-float(a.mean())/max(float(b.mean()),1e-30)),ci_low=lo,ci_high=hi))
        for other in controls:
            keys=[(stage,other,"stale"),(stage,other,"fresh"),(stage,adaptive,"stale"),(stage,adaptive,"fresh")]
            if all(k in groups for k in keys):
                for k in keys[1:]:paired(groups[keys[0]],groups[k])
                a,b,c,d=(batch_means(groups[k]) for k in keys)
                lo,hi=aging_ci(a,b,c,d) if not graph else (None,None)
                contrasts.append(dict(stage=stage,contrast="aging_log_ratio_difference",comparator=other,
                    estimate=float(logcontrast(a.mean(),b.mean(),c.mean(),d.mean())),ci_low=lo,ci_high=hi))
                a,b=paired(groups[(stage,adaptive,"stale")],groups[(stage,other,"fresh")])
                lo,hi=cluster_ci(a,b) if not graph else (None,None)
                contrasts.append(dict(stage=stage,contrast="stale_vs_fresh_control",comparator=other,
                    estimate=100*(1-float(a.mean())/max(float(b.mean()),1e-30)),ci_low=lo,ci_high=hi))
    write_csv(out/"summary.csv",summary);write_csv(out/"comparisons.csv",contrasts)
    # Policy workloads are projections in calls, not measured wall-clock time.
    cal_by={r["stage"]:r for r in cal}
    policies=[]
    for workload in ((1,100) if graph else (512,50000)):
        for m in sorted({r["method"] for r in rows}):
            for policy in (("zero",) if m=="zero" else ("always_fresh","never_refit","periodic3")):
                calls=extra=0.;rr=[];success=[];ok=True;refits=0
                for ep in range(4):
                    stage=f"epoch{ep}"
                    refit=m!="zero" and (ep==0 or policy=="always_fresh" or (policy=="periodic3" and ep==3))
                    age="none" if m=="zero" else "fresh" if refit else "stale"
                    v=groups.get((stage,m,age))
                    if not v:ok=False;break
                    if refit:
                        calls+=float(cal_by[stage]["nominal_per_arm_map_sample_calls"]);refits+=1
                        if graph and m.endswith("_graph"):extra+=1
                    calls+=workload*mean(v,"target_calls")
                    if graph:extra+=workload*mean(v,"target_extra_spmm")
                    rr.append(mean(v,"final_rr"));success.append(mean(v,"target_success"))
                if ok:
                    policies.append(dict(method=m,policy=policy,workload_per_snapshot=workload,refits=refits,
                        projected_total_map_calls=calls,projected_extra_spmm=extra,
                        mean_fixed_rr=float(np.mean(rr)),mean_target_success=float(np.mean(success)),minimum_target_success=min(success)))
    if policies:write_csv(out/"policy.csv",policies)
    return contrasts

def dataset_gates(contrasts,expected,adaptive_static,full):
    def take(kind):
        return [r["estimate"] for r in contrasts if r["stage"]=="epoch3" and r["contrast"]==kind and r["comparator"]==adaptive_static]
    stale,fresh,aging=take("stale_advantage"),take("fresh_advantage"),take("aging_log_ratio_difference")
    need=4 if expected==5 else 2
    complete=full and len(stale)==len(fresh)==len(aging)==expected
    sg=bool(complete and min(stale)>0 and np.median(stale)>=5)
    fg=bool(complete and min(fresh)>0 and np.median(fresh)>=5)
    ag=bool(complete and sum(x>0 for x in aging)>=need and np.median(aging)>0)
    return dict(complete_full=complete,stale_values=stale,fresh_values=fresh,aging_values=aging,
                stale_advantage_gate=sg,fresh_generalization_gate=fg,persistence_gate=ag,positive_persistence_claim=sg and ag)

def selftest():
    from torch import nn
    m=nn.Linear(4,3);base=snapshot(m)
    d=perturb(m,base,"weight",.1,91831);assert abs(d-.1)<1e-6
    assert torch.equal(m.bias,base["bias"])
    m.load_state_dict(base);assert param_drift(m,base,snapshot(m),"weight")==0
    rs=[dict(stage="epoch3",contrast=k,comparator="static",estimate=v)
        for _ in range(3) for k,v in (("stale_advantage",8.),("fresh_advantage",6.),("aging_log_ratio_difference",.2))]
    assert dataset_gates(rs,3,"static",True)["positive_persistence_claim"]
    assert not dataset_gates(rs,3,"static",False)["positive_persistence_claim"]
    print("SUITE_COMMON_SELFTEST_PASS")

if __name__=="__main__":selftest()
