"""Tests for the products replication without an external dataset."""
import csv
import json
import sys
import numpy as np
import torch

from experiments import ignn_products as p
from experiments.ignn_rfi import make_normalized_graph


def test_normalization_and_induced_graph():
    edges=np.array([[0,1,1,2,2,2,0],[1,0,0,1,2,2,1]],dtype=np.int64)
    A=p.binary_graph(edges,4)
    S=p.normalize_csr(A,torch.device("cpu")).to_dense()
    original=make_normalized_graph(torch.from_numpy(edges),4,"csr").float().to_dense()
    torch.testing.assert_close(S,original,atol=1e-7,rtol=1e-7)
    ids=np.array([0,2,3])
    small=p.normalize_csr(A[ids][:,ids],torch.device("cpu")).to_dense()
    torch.testing.assert_close(small,torch.eye(3))


def test_end_to_end_smoke(tmp_path,monkeypatch):
    out=tmp_path/"smoke"
    monkeypatch.setattr(sys,"argv",["ignn_products","--mode","smoke","--device","cpu","--out",str(out)])
    p.main()
    config=json.loads((out/"config.json").read_text())
    assert config["completed"] and config["evaluation_split"]=="valid"
    assert config["implicit_dimension"]==350*32
    assert (out/"trained_model.pt").is_file()
    assert len(list(csv.DictReader((out/"training.csv").open())))==2
    rows=list(csv.DictReader((out/"eval.csv").open()))
    assert len(rows)==config["expected_eval_rows"]==48
    assert all(int(r["total_nfe"])==int(r["init_nfe"])+int(r["solver_nfe"])+1 for r in rows)
    assert all(int(r["total_spmm"])==int(r["total_nfe"])+int(r["extra_spmm"]) for r in rows)
    assert all(np.isfinite(float(r["relative_residual"])) for r in rows)
    assert all(int(r["total_nfe"])==int(r["budget"]) for r in rows if not r["target"])
