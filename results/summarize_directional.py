"""Summarize locked RFI directional diagnostic; no significance test across four systems."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

EXPECTED=("ogbn-arxiv","ogbn-products","cifar10","imagenet")
METRICS=("q","b","a","e","bound","identity_error","static_error_ratio",
         "initial_rfi_rr","initial_static_rr","final_rfi_rr","final_static_rr")


def stats(values):
    v=np.asarray(values,dtype=float)
    return dict(mean=float(v.mean()),median=float(np.median(v)),
                q25=float(np.quantile(v,.25)),q75=float(np.quantile(v,.75)))


def analyze(paths):
    groups={}
    incomplete=[]
    for path in paths:
        cfg=json.loads((path/"config.json").read_text())
        if cfg.get("mode")!="full" or not cfg.get("completed"):
            incomplete.append(dict(path=str(path),reason="not completed full run"))
            continue
        dataset=cfg["dataset"]
        if dataset not in EXPECTED:
            raise ValueError(f"Unexpected dataset: {dataset}")
        for row in csv.DictReader((path/"directional.csv").open(newline="")):
            key=(dataset,row["cohort"])
            if dataset.startswith("ogbn"):
                if row["coefficient_provenance"] not in ("pinned_original","original_local_manifest"):
                    incomplete.append(dict(path=str(path),reason="secondary coefficients excluded from primary"))
                    continue
                unit=int(row["model_seed"])
            else:
                unit=int(row["sample"])
            bank=groups.setdefault(key,{})
            if unit in bank:
                raise ValueError(f"Duplicate observation: {key} {unit}")
            bank[unit]=row
    output={}
    for (dataset,cohort),bank in groups.items():
        rows=list(bank.values())
        eligible=[r for r in rows if int(r["eligible"])]
        graph=dataset.startswith("ogbn")
        expected=3 if graph else (256 if cohort=="calibration" else 128)
        gate=len(rows)==expected and len(eligible)>=(3 if graph else .8*expected)
        summary=dict(n=len(rows),eligible=len(eligible),expected=expected,coverage=len(eligible)/expected,
                     coverage_gate=bool(gate),technical_gate=False)
        if eligible:
            summary["metrics"]={m:stats([float(r[m]) for r in eligible]) for m in METRICS}
            identity=max(float(r["identity_error"]) for r in eligible)
            violation=max(float(r["e"])-float(r["bound"]) for r in eligible)
            summary["technical_gate"]=bool(identity<=5e-4 and violation<=5e-4)
            summary["fraction_actual_improvement"]=float(np.mean([float(r["e"])<1 for r in eligible]))
            summary["fraction_bound_below_one"]=float(np.mean([float(r["bound"])<1 for r in eligible]))
            st=np.asarray([float(r["final_static_rr"]) for r in eligible])
            rf=np.asarray([float(r["final_rfi_rr"]) for r in eligible])
            if st.mean()>0:
                summary["residual_reduction_ratio_of_means_pct"]=float(100*(1-rf.mean()/st.mean()))
            if graph and np.all(st>0):
                summary["mean_paired_model_reduction_pct"]=float(np.mean(100*(1-rf/st)))
            if not graph:
                strict=[r for r in eligible if int(r["strict"])]
                summary["strict_n"]=len(strict)
                summary["strict_metrics"]={m:stats([float(r[m]) for r in strict]) for m in ("q","b","a","e","bound")} if strict else {}
        output[f"{dataset}/{cohort}"]=summary
    ranks={}
    if all(f"{d}/evaluation" in output and output[f"{d}/evaluation"]["coverage_gate"]
           and output[f"{d}/evaluation"]["technical_gate"] for d in EXPECTED):
        q={d:output[f"{d}/evaluation"]["metrics"]["q"]["mean"] for d in EXPECTED}
        concordant=sum(q[a]<q[b] for i,a in enumerate(EXPECTED) for b in EXPECTED[i+1:])
        ties=sum(q[a]==q[b] for i,a in enumerate(EXPECTED) for b in EXPECTED[i+1:])
        ranks=dict(expected_order=list(EXPECTED),observed_order=sorted(q,key=q.get),
                   q=q,concordant_pairs=int(concordant),ties=int(ties),total_pairs=6,
                   arxiv_less_than_products=bool(q["ogbn-arxiv"]<q["ogbn-products"]),
                   interpretation="descriptive; not an independent replication or causal test")
    return dict(groups=output,rank_check=ranks,excluded_runs=incomplete)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs",nargs="+",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    result=analyze(a.runs)
    with a.out.open("x",encoding="utf-8") as h:
        json.dump(result,h,indent=2,allow_nan=False);h.write("\n")
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
