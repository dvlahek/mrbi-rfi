# Directional correction analysis

Read the [locked protocol](configs/rfi_directional_protocol.md) first. This branch is separate from main. Do not select or refit coefficients based on these results. The study is diagnostic, not a new inference algorithm, and no new training is required.

## Installation and CPU smoke

Use the existing MRBI/RFI environment. If dependencies are missing, install the hardware-appropriate PyTorch and torchvision first, then the existing requirements. On DGX Spark use the existing NVIDIA PyTorch container; do not replace its torch build. Do not reinstall working CUDA packages just for this branch.

```sh
python -m pip install -r requirements.txt
python -m experiments.rfi_directional_core
python -m pytest -q tests/test_rfi_directional.py
python -m experiments.graph_directional --mode smoke --device cpu --out outputs/directional_graph_smoke
```

The mathematical synthetic check does not require the upstream DEQ source, pretrained weights or datasets. The graph smoke needs the graph dependencies already used in the original repository. The smoke results are not scientific evidence.

## Frozen CIFAR-10 MDEQ

Original TorchDEQ revision: 4f6bd5fa66dd991cad74fcc847c88061764cf8db. If the clean pinned checkout is missing, obtain it as follows (do not change an existing working directory with uncommitted changes).

```sh
git clone https://github.com/locuslab/torchdeq.git ../torchdeq-reference
git -C ../torchdeq-reference checkout --detach 4f6bd5fa66dd991cad74fcc847c88061764cf8db
```

Use the checkpoint and exact original predictor/feedback tensors with their adjacent config.json files. See [settings and SHA-256 values](configs/README.md). The checkpoint comes from the pinned upstream documentation, the original fitted tensors from your original runs. They are not generated or silently substituted. CIFAR-10 downloads through torchvision if missing. The first run uses eight original calibration images, in batches of two. Full runs use the locked batch of eight, all 256 calibration images and 128 fixed original test images. Use a fresh output directory for every run. Example PowerShell commands from repository root (adjust paths only to point to the original artifacts).

```powershell
python -u -m experiments.mdeq_directional `
  --dataset cifar10 --mode preflight --device cuda --batch 2 `
  --upstream ../torchdeq-multistart `
  --checkpoint "$HOME/Downloads/mdeq_cifar.pth" `
  --predictors ../outputs/mdeq_learned/predictors.pt `
  --feedback ../outputs/mdeq_feedback/feedback.pt `
  --data ../torchdeq-reference/deq-zoo/mdeq/mdeq_cifar/data `
  --out ../outputs/directional_cifar_preflight
```

If successful, repeat with batch 8 and a different output directory to check the full-run memory footprint. Only then change mode to full and use a new directory (e.g. ../outputs/directional_cifar_full). Full uses batch 8 by default. Forward AD is tried first and a reverse-over-reverse exact AD fallback is explicitly recorded. An out-of-memory or unsupported-operator failure must be reported; no finite-difference estimate is substituted. Preflight does not select any scientific settings.

## ImageNet

Requires the original ImageNet MDEQ checkpoint, the original predictors.pt and feedback.pt alongside their shared run config.json, and the official ImageNet dataset with the devkit. Download the checkpoint from the pinned upstream documentation, and provide the ImageNet root used in the original run. The data are not bundled. The run verifies the original evaluation permutation and class mapping. Example:

```sh
python -u -m experiments.mdeq_directional --dataset imagenet --mode preflight --device cuda --batch 1 \
  --upstream ../torchdeq-reference --checkpoint ~/Downloads/mdeq_imagenet.pth \
  --predictors outputs/mdeq_imagenet_experiment/predictors.pt \
  --feedback outputs/mdeq_imagenet_experiment/feedback.pt \
  --data /path/to/imagenet --out outputs/directional_imagenet_preflight
```

For full, use mode full, batch 2 and a fresh output directory. Both image runs require reference coverage of at least 80% for primary interpretation. The strict-reference sensitivity subset is also reported.

## Graphs

Run one seed per process. Original official OGB data are downloaded by the existing loaders as needed. Trust the cache flag only for an official dataset cache in a trusted directory. Products uses the exact checkpoint and coefficient Git blobs already released in artifacts/ogbn-products. Arxiv checkpoints are already released, but its original coefficient files and adjacent original config.json must come from the original output directories. Example paths from repository root:

```sh
python -u -m experiments.graph_directional --dataset ogbn-arxiv --mode preflight --device cuda \
  --seed 0 --trust-ogb-cache --data-root data/ogb \
  --coefficients outputs/ignn_test_s0/coefficients.pt --out outputs/directional_arxiv_s0_preflight

python -u -m experiments.graph_directional --dataset ogbn-products --mode preflight --device cuda \
  --seed 0 --trust-ogb-cache --data-root data/ogb-products \
  --out outputs/directional_products_s0_preflight
```

For full, change mode to full and use fresh directories, for seeds 0, 1, 2. No training occurs. Preflight diagnoses only the induced calibration graph, but original graph preparation still loads the full graph. Run Products on Spark (GB10) due to memory requirements; do not assume the laptop can handle it. If arxiv original coefficients cannot be recovered, --refit-arxiv without --coefficients permits a clearly marked secondary refit with the frozen model and original fitting code. Those results are not used in the primary four-system rank check. There is no analogous refit for Products.

## Outputs and interpretation

Each run writes config.json and directional.csv. Keep the whole directory and any error log. A completed full run is needed for primary analysis. The initial corrected state is checked against the original initializer implementation. The downstream solver and total online budget are checked separately from the additional diagnostic evaluations. Graph rows represent an entire graph model, not independent nodes. The code checks the RFI and matched static controls; no additional learned or scalar baseline is needed for this primary directional comparison. Existing comparisons with those controls remain separate evidence.

```sh
python -m results.summarize_directional outputs/directional_cifar_full \
  outputs/directional_imagenet_full \
  outputs/directional_arxiv_s0_full outputs/directional_arxiv_s1_full outputs/directional_arxiv_s2_full \
  outputs/directional_products_s0_full outputs/directional_products_s1_full outputs/directional_products_s2_full \
  --out outputs/directional_summary.json
```

Use the actual output paths. The script also accepts a partial set of runs, reports available groups and omits the four-system rank result if any primary group is missing or fails a gate. Technical check: maximum relative vector identity discrepancy and maximum triangle-inequality violation must be at most 5e-4 in float32; otherwise no primary rank claim. The hypothesis may fail, and the study must report that fact without changing the rank criterion. No GitHub Actions. No manuscript changes.
