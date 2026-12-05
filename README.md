# MRBI and RFI

Dino Vlahek and Dijana Oreški  
Faculty of Organization and Informatics, University of Zagreb, Croatia

This repository accompanies the study *Initialization as Inference Design in Implicit Equilibrium Models via Multiscale Residual Localization and Feedback*.

MRBI determines a candidate initial state by minimizing a multiscale residual objective. RFI estimates the correction of a learned initial state from its residual. The latter requires two evaluations of the implicit layer, after which the numerical solver is applied without changing its update rule.

The implementations of MRBI are in `original/code02/mrbi.py` and `mrbi/v1_1.py`. The latter corrects the continuation schedule. The RFI implementation is in `experiments/mdeq_feedback.py`, together with the local and cross-resolution variants. The experiments use the same numerical solver within each initialization comparison, except for the adapted learned-solver comparisons.

## Installation

The experiments use Python, NumPy, SciPy, scikit-learn and PyTorch. The MDEQ experiments were conducted with PyTorch 2.13.0+cu130 on an NVIDIA GeForce RTX 5070 Ti Laptop GPU. Install a PyTorch and torchvision combination suitable for the local hardware, then install the remaining packages.

```sh
python -m pip install -r requirements.txt
python -m pytest -q
```

## Experiments

The following experiments use the Breast Cancer dataset provided by scikit-learn.

```sh
python -m experiments.weight_initialization
python -m experiments.historical_multistart_matched
python -m experiments.dense_mrbi_reduction
```

For experiments on trained equilibrium models, see [experiment settings and commands](configs/README.md). The MDEQ implementation and pretrained networks are obtained from [TorchDEQ](https://github.com/locuslab/torchdeq).

## Results

The [results directory](results/) contains the aggregate numerical results reported in the study, including the additional comparisons. At ten evaluations using Anderson acceleration, RFI-cross reduced the mean relative residual over Learned2 by 12.02% on CIFAR-10 and by 7.60% on ImageNet. The comparison uses the same number of implicit-layer evaluations. The matched local correction achieved comparable results.

```sh
python results/summary.py
```

The CSV files contain aggregate values, not individual predictions or residual observations. Pretrained backbone weights and the fitted initializer and controller tensors are not included. The confirmation scripts retain their SHA-256 checks for the original fitted artifacts. See [settings](configs/README.md) for the required files. The released summaries can be inspected without downloading the models.
