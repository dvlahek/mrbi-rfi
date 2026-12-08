"""Export a compact, stratified subset of the official extracted ImageNet train tree."""
import argparse, hashlib, json, random, shutil
from pathlib import Path

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda:f.read(1024*1024),b""):h.update(buf)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train",type=Path,required=True,help="Extracted official ILSVRC2012 train folder")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--per-class",type=int,default=10)
    a=p.parse_args()
    classes=sorted(x for x in a.train.iterdir() if x.is_dir())
    if len(classes)!=1000 or any(not (len(x.name)==9 and x.name.startswith("n") and x.name[1:].isdigit()) for x in classes):
        raise RuntimeError("Expected 1000 official WNID directories, not a validation tree")
    if a.per_class<1:p.error("positive per-class count required")
    files=[]
    a.out.mkdir(parents=True,exist_ok=False)
    for i,cl in enumerate(classes):
        images=sorted(x for x in cl.iterdir() if x.is_file() and x.suffix.lower() in (".jpeg",".jpg"))
        # Official train filenames begin with class WNID; validation filenames do not.
        if len(images)<a.per_class or any(not x.name.startswith(cl.name+"_") for x in images):
            raise RuntimeError("Source does not have official training filenames: "+str(cl))
        dest=a.out/"train"/cl.name;dest.mkdir(parents=True)
        for src in random.Random(867311+i).sample(images,a.per_class):
            path=dest/src.name;shutil.copy2(src,path)
            files.append(dict(path=path.relative_to(a.out).as_posix(),class_index=i,sha256=sha(path)))
        if (i+1)%100==0:print(f"{i+1}/1000 classes",flush=True)
    (a.out/"manifest.json").write_text(json.dumps(dict(source="official ILSVRC2012 training data",source_split="train",
        source_path=str(a.train.resolve()),sampling="fixed per-class random without replacement",per_class=a.per_class,
        seed_base=867311,files=files),indent=2)+"\n",encoding="utf-8")
    print("EXPORTED",len(files),a.out,flush=True)
if __name__=="__main__":main()
