"""Single cross-platform launcher; sequential isolated workers, logs and CSV/JSON ZIP."""
import argparse, csv, datetime, json, os, subprocess, sys, zipfile
from pathlib import Path

DATASETS=("cifar10","cifar100","imagenet","ogbn-arxiv")
REVISION="4f6bd5fa66dd991cad74fcc847c88061764cf8db"

def run(cmd,log):
    print("RUN",subprocess.list2cmdline(cmd),flush=True)
    with log.open("w",encoding="utf-8") as f:
        f.write(subprocess.list2cmdline(cmd)+"\n");f.flush()
        env=dict(os.environ,PYTHONUNBUFFERED="1",PYTHONIOENCODING="utf-8")
        with subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                              text=True,encoding="utf-8",errors="replace",env=env,bufsize=1) as p:
            for line in p.stdout:
                f.write(line);f.flush()
                print(line,end="",flush=True)
            return p.wait()

def jsonfile(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf-8")

def archive(out):
    path=out.with_suffix(".zip")
    with zipfile.ZipFile(path,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for p in sorted(out.rglob("*")):
            if p.is_file() and p.suffix.lower() in (".csv",".json",".log",".md",".txt"):
                z.write(p,p.relative_to(out.parent))
    return path

def timing_summary(out):
    import statistics
    rows=[]
    for p in sorted(out.glob("*/seed*/timing/eval.csv")):
        groups={}
        with p.open(newline="",encoding="utf-8") as f:
            for r in csv.DictReader(f):
                key=(r["method"],r["age"])
                groups.setdefault(key,{})[(r["repeat"],r["batch"])]=float(r["target_batch_seconds"])
        for (m,age),v in groups.items():
            batch_ids=sorted({b for rep,b in v})
            med=[statistics.median([v[(rep,b)] for rep in ("0","1","2")]) for b in batch_ids]
            rows.append(dict(dataset=p.parents[2].name,seed=p.parents[1].name,method=m,age=age,
                             batches=len(med),mean_median_target_batch_seconds=statistics.mean(med)))
    if rows:
        with (out/"timing_summary.csv").open("w",newline="",encoding="utf-8") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    fits=[]
    for p in sorted(out.glob("*/seed*/timing/calibration_timing.csv")):
        groups={}
        with p.open(newline="",encoding="utf-8") as f:
            for r in csv.DictReader(f):groups.setdefault(r["method"],[]).append(r)
        for m,v in groups.items():
            if len(v)!=3:raise RuntimeError("Incomplete standalone timing")
            fits.append(dict(dataset=p.parents[2].name,seed=p.parents[1].name,method=m,repeats=len(v),
                median_calibration_seconds=statistics.median(float(r["fit_seconds"]) for r in v),
                max_relative_coefficient_difference=max(float(r["relative_coefficient_difference"]) for r in v)))
    if fits:
        with (out/"calibration_timing_summary.csv").open("w",newline="",encoding="utf-8") as f:
            w=csv.DictWriter(f,fieldnames=list(fits[0]));w.writeheader();w.writerows(fits)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("preflight","full"),default="preflight")
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    p.add_argument("--only",nargs="+",choices=DATASETS,default=list(DATASETS))
    p.add_argument("--upstream",type=Path,default=Path("../torchdeq-multistart"))
    p.add_argument("--warmup-root",type=Path,default=Path("../outputs"))
    p.add_argument("--cifar-data",type=Path,default=Path("../torchdeq-reference/deq-zoo/mdeq/mdeq_cifar/data/cifar10"))
    p.add_argument("--imagenet-data",type=Path,default=Path("E:/datasets/imagenet"))
    p.add_argument("--imagenet-checkpoint",type=Path,default=Path.home()/"Downloads"/"mdeq_imagenet.pth")
    p.add_argument("--ogb-data",type=Path,default=None)
    p.add_argument("--graph-checkpoints",type=Path,default=Path("artifacts/ogbn-arxiv"))
    p.add_argument("--trust-ogb-cache",action="store_true",help="Only for your trusted official OGB cache")
    p.add_argument("--no-perturbations",action="store_true")
    p.add_argument("--out",type=Path)
    p.add_argument("--seeds",type=int,nargs="+",help="Targeted seed completion for a single image dataset")
    a=p.parse_args()
    if len(set(a.only))!=len(a.only):p.error("Duplicate dataset")
    if a.seeds is not None and (len(a.only)!=1 or a.only[0]=="ogbn-arxiv"):p.error("--seeds requires one image dataset")
    if a.ogb_data is None:
        candidates=[Path("data/ogb"),Path("../data/ogb"),Path("E:/datasets/ogb"),Path("E:/datasets")]
        a.ogb_data=next((v for v in candidates if (v/"ogbn_arxiv").is_dir()),candidates[0])
    out=(a.out or Path("../outputs")/("rfi_persistence_suite_"+a.mode+"_"+datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))).resolve()
    out.mkdir(parents=True,exist_ok=False)
    meta=dict(mode=a.mode,requested=a.only,device=a.device,completed=False,
        arguments={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},status={})
    jsonfile(out/"suite_config.json",meta)
    py=[sys.executable,"-u","-m"]
    selftests=["experiments.rfi_calibration_persistence","experiments.rfi_persistence_suite_common"]
    for i,mod in enumerate(selftests):
        code=run(py+[mod]+(["--mode","selftest"] if i==0 else []),out/f"selftest_{i}.log")
        if code:
            meta["selftest_failed"]=mod;jsonfile(out/"suite_config.json",meta)
            print("RESULT ZIP",archive(out),flush=True);raise SystemExit(code)
    for dataset in a.only:
        dest=out/dataset
        if dataset=="imagenet" and (not a.imagenet_data.exists() or not a.imagenet_checkpoint.is_file()):
            meta["status"][dataset]=dict(state="unavailable",reason="Official ImageNet root or pinned checkpoint missing")
            jsonfile(out/"suite_config.json",meta);continue
        common=["--mode",a.mode,"--device",a.device,"--out",str(dest)]
        if a.no_perturbations:common+=["--no-perturbations"]
        if dataset=="ogbn-arxiv":
            cmd=py+["experiments.rfi_persistence_suite_graph"]+common+["--data-root",str(a.ogb_data),"--checkpoint-root",str(a.graph_checkpoints)]
            if a.trust_ogb_cache:cmd+=["--trust-ogb-cache"]
        else:
            cmd=py+["experiments.rfi_persistence_suite_images"]+common+["--dataset",dataset,
                "--upstream",str(a.upstream),"--warmup-root",str(a.warmup_root),"--cifar-data",str(a.cifar_data),
                "--imagenet-data",str(a.imagenet_data),"--imagenet-checkpoint",str(a.imagenet_checkpoint)]
            if a.seeds is not None:cmd+=["--seeds"]+[str(s) for s in a.seeds]
        try:
            code=run(cmd,out/(dataset+".log"))
            cfg=json.loads((dest/"config.json").read_text()) if (dest/"config.json").is_file() else {}
            meta["status"][dataset]=dict(state="completed" if code==0 and cfg.get("completed") else "failed",
                exit_code=code,actual_trajectory_complete=cfg.get("actual_trajectory_complete",cfg.get("completed")),
                perturbations_complete=cfg.get("perturbations_complete"))
        except Exception as e:
            meta["status"][dataset]=dict(state="failed",reason=repr(e))
        jsonfile(out/"suite_config.json",meta)
    try:timing_summary(out)
    except Exception as e:meta["timing_summary_error"]=repr(e)
    meta["completed"]=all(v["state"]=="completed" and v.get("actual_trajectory_complete")
                          and v.get("perturbations_complete") and all(x is True for x in v["perturbations_complete"])
                          for v in meta["status"].values()) and len(meta["status"])==len(a.only)
    if a.seeds is not None:
        meta["completed"]=False
        meta["targeted_seed_run"]=True
    jsonfile(out/"suite_config.json",meta)
    path=archive(out)
    print("SUITE_STATUS",json.dumps(meta["status"]),flush=True)
    print("RESULT ZIP",path,flush=True)
    if not meta["completed"]:raise SystemExit(2)
if __name__=="__main__":main()
