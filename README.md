# MRBI and RFI

Dino Vlahek and Dijana Oreški  
Faculty of Organization and Informatics, University of Zagreb, Croatia

This repository accompanies the study *Initialization as Inference Design in Implicit Equilibrium Models via Multiscale Residual Localization and Feedback*.

MRBI constructs candidate initial states from residual information without reference equilibria or initializer training. Its hybrid strategy invokes candidate construction selectively. RFI avoids the cost of online candidate optimization by fitting a residual correction operator to reference equilibria before inference. Given the fitted coefficients, RFI requires two evaluations of the implicit layer for initialization and leaves the solver update rule unchanged.

The implementations of MRBI are in `original/code02/mrbi.py` and `mrbi/v1_1.py`. The latter corrects the continuation schedule. The RFI implementation for image equilibrium models is in `experiments/mdeq_feedback.py`. The graph experiments are in `experiments/ignn_rfi.py` and `experiments/ignn_products.py`, and the training experiments are in `experiments/mdeq_training.py` and `experiments/mdeq_warmup_training.py`. The same numerical solver is used within each initialization comparison, except for the adapted learned-solver comparisons.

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

For experiments on trained equilibrium models, including CIFAR-10, ImageNet and ogbn-arxiv, see [experiment settings and commands](configs/README.md). The MDEQ implementation and pretrained networks are obtained from [TorchDEQ](https://github.com/locuslab/torchdeq). The three ogbn-arxiv checkpoints are included in `artifacts/ogbn-arxiv/`. The original training source and its license are included in `reproduction/`. The ogbn-products experiment trains its three models directly from the official OGB data. The random-weight MDEQ training experiment does not require pretrained parameters.

The fixed-budget CIFAR-10 multistart comparison is documented in [README_MULTISTART.md](README_MULTISTART.md) and its [locked protocol](configs/mdeq_multistart_protocol.md). The [aggregate results and original run configuration](results/mdeq_multistart/) and [summary reconstruction script](results/summarize_multistart.py) are included. The raw and per-image evaluation records are available in [results/revision/multistart](results/revision/multistart/). Both sequential multistart variants yielded higher mean relative residuals than a single zero-initialized solve at all five tested budgets. This does not establish superiority over adaptive or parallel restart policies.

A small graph example can be run on a CPU without downloading the dataset.

```sh
python -m experiments.ignn_rfi --smoke --device cpu --out outputs/ignn_smoke --budgets 4 8 --repeats 1
```

## Additional experiments

The MRBI gradient and guided-restart experiments, controlled RFI comparisons, directional analysis, calibration reuse and ImageNet fine-tuning are available directly on `main`. See [reproduction notes](REPRODUCIBILITY.md) for the corresponding runners and protocols.

## Results

The [results directory](results/) contains selected numerical results reported in the study. At ten evaluations using Anderson acceleration, RFI-cross reduced the mean relative residual over Learned2 by 12.02% on CIFAR-10 and by 7.60% on ImageNet. The comparison uses the same number of implicit-layer evaluations. Against Static-cross, which also matches the number of fitted coefficients, the reductions were 9.52% and 6.93%, respectively. The matched local correction achieved comparable results.

On ogbn-arxiv, the mean reduction in relative residual over Static-graph at eight evaluations was 30.03%. The two initializers use the same number of fitted coefficients and sparse matrix multiplications at this budget. The mean reduction in online time to a tolerance of 0.001 was 14.30% over Static-graph, excluding calibration. The graph experiments use three trained models on the same transductive graph.

On ogbn-products (2,449,029 nodes; 78,368,928 equilibrium coordinates), the mean paired reduction in relative residual over Static-graph was 10.34% at eight Anderson05 evaluations, with reductions on all three model seeds. The online time to a tolerance of 0.001 was comparable (RFI-graph 0.09% longer using within-model median timings). At budgets 16 and 32 the static control achieved lower residuals. The primary comparisons were fixed before real-data evaluation. See [the protocol](configs/ogbn_products_protocol.md). The original trained weights, fitted corrections, per-seed configurations and complete evaluation, calibration and training records are included in [artifacts/ogbn-products](artifacts/ogbn-products/). The [results directory](results/) includes the combined CSV records and scripts to reconstruct the reported summaries and plot.

During MDEQ training, RFI-cross reduced the number of solver evaluations by 11.60% relative to zero initialization across five seeds. The reduction in continuation evaluations was 1.53% when calibration was included. The experiment does not establish an improvement in classification accuracy or total training time.

```sh
python results/summary.py
```

The [archived revision results](results/revision/) contain numerical records, paired observations for the archived comparisons, selected fitted coefficients, experiment configurations and verification scripts. To reconstruct and check the archived results without GPU inference or training, install the analysis dependencies described in the [archive guide](results/revision/README.md) and run:

```sh
python results/revision/verify_all.py
```

Both graph experiments include final graph-level evaluation records; the random-weight training experiment includes per-epoch summaries. Exact neural-model reruns require the upstream checkpoints and, for some comparisons, original fitted tensors and configurations that are not included. See [the reproduction guide](REPRODUCIBILITY.md) and [experiment settings](configs/README.md) for artifact requirements. Archive verification is distinct from independently repeating model inference and training.

## License

The authors' software in this repository is distributed under the [MIT License](LICENSE). External datasets, upstream implementations and checkpoints remain subject to their respective terms.
