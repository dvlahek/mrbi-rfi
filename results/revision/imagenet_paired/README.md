# Stage 40 secondary matched-static analysis

`eval.csv` and `config.json` are the original ImageNet experiment output supplied by the author. All 36,000 rows, 1,000 evaluation IDs, 36 solver/budget/method cells and total NFE checks agree with the manifest. The ImageNet primary endpoint and controls remain those in the original configuration. `predictors.pt` and `feedback.pt` are the original supplied fitted operators; SHA-256 digests match the manifest. The pretrained checkpoint and dataset are not bundled.

Run `python analyze_paired.py` with NumPy, pandas and SciPy installed. It reads ImageNet raw evaluations and the existing CIFAR-10 multistart evaluation file at `../multistart/eval.csv`. The output is `paired_secondary.csv`. The batch bootstrap uses 10,000 resamples, fixed seed 20261207, and the original paired batch IDs. The batch Wilcoxon tests and image-level McNemar tests are secondary and unadjusted. No new inference or fitting is performed.
