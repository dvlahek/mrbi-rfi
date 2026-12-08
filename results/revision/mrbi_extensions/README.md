# Reference-free MRBI extension data

Four original result sets retained unchanged, with all methods and budgets. Run configurations specify exact commits. Protocols: `configs/mrbi_extreme_recheck_protocol.md` on `validation/mrbi-extreme-recheck`; `configs/mrbi_ag_protocol.md`, `configs/mrbi_ag_e2_protocol.md` on `validation/mrbi-analytical-gradient`; `configs/mrbi_gr_protocol.md` on `validation/mrbi-guided-restart`. Repository: https://github.com/dvlahek/mrbi-rfi. E1 reuses the Extreme development cohort; E2 and E3 use separate samples and matrix seeds.

- extreme: 5600 rows, unique keys, caps and success labels checked; commit 74d0d0b5337566813c1d5d201ee8ea4da6cae4b1
- E1: 6400 rows, unique keys, caps and success labels checked; commit a4256fc5e34f105a07ab24951475aee1e6326034
- E2: 11200 rows, unique keys, caps and success labels checked; commit 6ad7b4fc55ee54f06bdf8355fb00787aa0a3f83e
- E3: 20000 rows, unique keys, caps and success labels checked; commit bcf9257fc2369b7639474f3eaab1497a3a46ae5f
- E1/E2/E3 configuration hashes and disjoint evaluation IDs verified.
- E3: 12,295 restart records reconcile with total F/J including final check.
- All four overall aggregate tables recomputed and matched.
- E2 correction: 37.81% (not 38.19%) reduction in mean initial residual, 172/172 pairs.

No new numerical inference was run during manuscript preparation. E2/E3 configuration records a local modification of scripts/run_multistart.sh; the run entrypoints are separate Python modules. This is not a clean-tree or independent rerun certification.
