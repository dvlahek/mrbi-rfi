# Actual-checkpoint calibration persistence

Protocol: https://github.com/dvlahek/mrbi-rfi/blob/94d608fe75eda19879f596dfc345d9aec354872e/configs/rfi_calibration_persistence_protocol.md

Runner: https://github.com/dvlahek/mrbi-rfi/blob/077f4f18934e57e726e46bad01fc788f12b3c0db/experiments/rfi_calibration_persistence.py

All original CSV and JSON files from `rfi_persistence_full.zip` are retained here. The original archive also contains ten coefficient tensors whose hashes and parameter counts appear in `coefficients_manifest.json`. They are not duplicated here. Source model checkpoints are required for an independent inference rerun and were not supplied in that archive.

`python verify_persistence.py` requires NumPy, pandas and PyTorch. It checks recorded provenance, reproduces split IDs, verifies all image-method keys, fixed/target call limits, calibration counts, all 40 paired estimates and 10,000-draw confidence intervals, summary arithmetic and prespecified gates. It also reproduces `recomputed_comparisons.csv` and `secondary_by_seed.csv`. These are record-level checks, not re-execution of the neural model. The recorded drift is raw parameter-vector drift. All 5 training seeds share the same 512 evaluation images. The within-seed intervals do not establish population-level model generalization.
Original archive SHA-256: 080c4eba11da1d44b4f3f256b9a00e285c539c3e45f1abcb8f2707abc4f2def9
