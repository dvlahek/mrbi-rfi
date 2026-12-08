"""Exploratory exact two-sided McNemar tests, separate final checkpoints."""
import csv, io, math, zipfile
from pathlib import Path

def exact(a,b):
    n=a+b
    return min(1.,2*sum(math.comb(n,k) for k in range(min(a,b)+1))/2**n) if n else 1.

with zipfile.ZipFile(Path(__file__).with_name("imagenet.zip")) as z:
    for name in sorted(z.namelist()):
        if not name.endswith("/validation.csv"):
            continue
        rows=list(csv.DictReader(io.StringIO(z.read(name).decode())))
        final={}
        for r in rows:
            if r["stage"]=="final":
                final.setdefault(r["owner"],{})[r["sample"]]=r
        rfi=final["adaptive_residual_local"]
        for control in ("zero","learned2"):
            base=final[control]
            assert len(rfi)==512 and set(rfi)==set(base)
            for metric in ("correct","correct5"):
                a=sum(int(rfi[i][metric])>int(base[i][metric]) for i in rfi)
                b=sum(int(rfi[i][metric])<int(base[i][metric]) for i in rfi)
                print(name.split("/")[-2],control,metric,a,b,f"p={exact(a,b):.6f}")
