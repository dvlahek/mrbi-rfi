"""Download fixed official ImageNet subsets directly via authorized HF Parquet range reads."""
import argparse, hashlib, io, json, random, re, urllib.request
from pathlib import Path
from PIL import Image

REPO="ILSVRC/imagenet-1k"
INDEX="https://storage.googleapis.com/download.tensorflow.org/data/imagenet_class_index.json"
SEEDS={"train":867311,"validation":867312}

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--train-count",type=int,default=10000)
    p.add_argument("--val-count",type=int,default=2048)
    a=p.parse_args()
    from huggingface_hub import HfApi,HfFileSystem,get_token
    import pyarrow.parquet as pq
    token=get_token()
    if not token:raise RuntimeError("Accept ImageNet terms on Hugging Face, then run hf auth login on Spark")
    api=HfApi(token=token)
    revision=api.dataset_info(REPO).sha
    files=api.list_repo_files(REPO,repo_type="dataset",revision=revision)
    fs=HfFileSystem(token=token)
    with urllib.request.urlopen(INDEX,timeout=60) as r:index=json.load(r)
    wnids=[index[str(i)][0] for i in range(1000)]
    if wnids!=sorted(set(wnids)) or any(not re.fullmatch(r"n\d{8}",w) for w in wnids):raise RuntimeError("Canonical ImageNet index mismatch")
    root=a.out.resolve();root.mkdir(parents=True,exist_ok=False)
    result=dict(source=REPO,revision=revision,source_index=INDEX,wnids=wnids,
                sampling="fixed shard-stratified random row groups and rows; not a full dataset",splits={})
    for split,count in (("train",a.train_count),("validation",a.val_count)):
        paths=sorted(x for x in files if Path(x).name.startswith(split+"-") and x.endswith(".parquet"))
        if not paths or count<len(paths):raise RuntimeError("Unexpected parquet layout or requested count")
        rng=random.Random(SEEDS[split]);rng.shuffle(paths)
        out=root/split;out.mkdir();records=[]
        names=set();seen_hash=set()
        for fi,path in enumerate(paths):
            quota=count//len(paths)+(fi<count%len(paths))
            remote=f"datasets/{REPO}@{revision}/{path}"
            with fs.open(remote,"rb",block_size=4*1024*1024) as handle:
                pf=pq.ParquetFile(handle)
                groups=list(range(pf.num_row_groups));rng.shuffle(groups)
                done=0
                for gi in groups:
                    # Only selected row groups are requested, not all archive files.
                    table=pf.read_row_group(gi,columns=["image","label"])
                    ix=list(range(len(table)));rng.shuffle(ix)
                    for j in ix:
                        if done==quota:break
                        r=table.slice(j,1).to_pylist()[0];label=int(r["label"]);im=r["image"]
                        if not 0<=label<1000:raise RuntimeError("Bad label")
                        source=Path(im["path"]).name
                        if split=="train" and not source.startswith(wnids[label]+"_"):
                            raise RuntimeError(f"Training filename/label mapping mismatch: {source}, {label}")
                        if split=="validation" and not source.startswith("ILSVRC2012_val_"):
                            raise RuntimeError("Unexpected official validation filename: "+source)
                        raw=im["bytes"]
                        if not raw:raise RuntimeError("Missing embedded image bytes")
                        h=hashlib.sha256(raw).hexdigest()
                        if source in names or h in seen_hash:continue
                        # Preserve original bytes; check image integrity without re-encoding.
                        with Image.open(io.BytesIO(raw)) as pic:pic.verify()
                        dest=out/(str(len(records)).zfill(6)+".img");dest.write_bytes(raw)
                        records.append(dict(path=dest.relative_to(root).as_posix(),label=label,
                            source_name=source,sha256=h,shard=path,row_group=gi,row=j))
                        names.add(source);seen_hash.add(h);done+=1
                    if done==quota:break
                if done!=quota:raise RuntimeError("Not enough unique rows in "+path)
            if (fi+1)%10==0 or fi==0 or fi+1==len(paths):
                print(f"{split} shards {fi+1}/{len(paths)} images {len(records)}/{count}",flush=True)
        if len(records)!=count:raise RuntimeError("Incomplete subset")
        result["splits"][split]=dict(count=count,seed=SEEDS[split],classes=len({r["label"] for r in records}),records=records)
        print(split,"class coverage",result["splits"][split]["classes"],flush=True)
    # No exact duplicate bytes or source IDs across train and validation.
    tr=result["splits"]["train"]["records"];va=result["splits"]["validation"]["records"]
    if {r["sha256"] for r in tr}&{r["sha256"] for r in va}:raise RuntimeError("Exact duplicate across splits")
    (root/"manifest.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print("DATA_READY",root,flush=True)
if __name__=="__main__":main()
