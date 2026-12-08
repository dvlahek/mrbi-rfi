# Adaptive-query validation — Stage 44

These directories contain the original supplied outputs of the two frozen MDEQ studies, with the original manifests and fitted correction tensors. The cross-resolution factorial and pointwise extension share calibration and evaluation images. Do not treat the two operator families as independent replicates.

- Cross-resolution code and locked protocol: https://github.com/dvlahek/mrbi-rfi/tree/835171b3024e12b7dc1741954cbb125736f86aa6
- Pointwise code and locked protocol: https://github.com/dvlahek/mrbi-rfi/tree/c287e2b963d06f89312ef424d71d4dfc9284f833
- To verify from the raw CSVs: `python verify_adaptive_query.py` (NumPy and pandas). The script recomputes 28 summaries, 30 paired contrasts and their batch-bootstrap intervals, fixed-budget accounting, mechanism gates and deployment projections. It writes the secondary factorial interaction and the timing projection check. The original run CSVs and tensors are not modified.

Exact reruns require the frozen original MDEQ checkpoints and predictor/feedback artifacts with their manifests, as specified by the respective runner. This package contains the new fitted correction tensors and the original supplied ImageNet tensors, but not every original frozen artifact needed by earlier CIFAR-10 experiments. No GPU rerun was performed during manuscript editing.
