# CIFAR-10 MDEQ multistart supplement

Supplementary fixed-budget comparison on the frozen pretrained CIFAR-10 MDEQ. See [fixed protocol](configs/mdeq_multistart_protocol.md).

Use the existing MRBI/RFI repository checkout and original experiment artifacts. Install PyTorch/torchvision for the local hardware, then `python -m pip install -r requirements-multistart.txt`. The CPU synthetic tests do not need upstream weights, data or a GPU:

```sh
python -m pytest -q tests/test_mdeq_multistart.py
python -m experiments.mdeq_multistart --mode synthetic
```

The original CIFAR checkpoint is available from the [pinned upstream MDEQ documentation](https://github.com/locuslab/torchdeq/tree/4f6bd5fa66dd991cad74fcc847c88061764cf8db/deq-zoo/mdeq), and the original fitted predictor/feedback files must be copied from the original runs. Paths (including both adjacent config.json files) are documented in `configs/README.md`. These fitted tensors are not in the public repository. Do not substitute regenerated tensors: the SHA-256 checks intentionally reject them. The script clones the pinned upstream code if missing; torchvision downloads CIFAR-10 automatically. For the checkpoint, use the upstream link or existing local file. No unverified URL is used for fitted artifacts.

```sh
# On a GPU machine, with original artifacts in their usual locations:
bash scripts/run_multistart.sh preflight --device cuda
bash scripts/run_multistart.sh full --device cuda
```

Override paths with environment variables `TORCHDEQ_ROOT`, `MDEQ_CHECKPOINT`, `MDEQ_PREDICTORS`, `MDEQ_FEEDBACK`, `MULTISTART_OUT`, and (for the full run) `MULTISTART_PREFLIGHT`. `--data /path/to/cifar10` sets the dataset cache. On DGX Spark use its existing CUDA-enabled PyTorch container and do not replace its torch build. On a CPU machine use `--device cpu` for preflight if necessary. Full run has fixed batch 8 and 1,000 test images. Use new output directories; preserve failed runs. No GitHub Actions.

The full run writes `config.json`, `eval.csv`, `calibration.csv`, `summary.csv`, `comparisons.csv`, `per_image.csv` and both figure formats. The summary script can be rerun on an ordinary CPU after copying the outputs. The preflight uses only training images. The protocol was fixed before real-data evaluation. The recorded aggregate results and run configuration are in [results/mdeq_multistart](results/mdeq_multistart/). Complete raw and per-image evaluation records are available in [results/revision/multistart](results/revision/multistart/). From the repository root, run `python results/summarize_multistart.py results/revision/multistart` to reconstruct the summaries.
